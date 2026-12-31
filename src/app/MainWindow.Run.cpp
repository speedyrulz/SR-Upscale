// Upscaling (UI design 3.4, 5.3 and 6): the job of each file, Upscale and Cancel with progress and time left, the
// tiles under the viewport computed on demand, the viewer's "after" side composed as tiles finish, and the result
// written as a PNG with its parameter record, or as a JPEG or lossless WebP (without one); beside the image, in one
// folder, or in a copy of the folder tree with the sidecar files (TreeCopy.h); black-and-white sources as greyscale
// (Grey.h).
#include "pch.h"
#include "MainWindow.xaml.h"
#include "AfterPicture.h"
#include "TextFit.h"

#include "Announce.h"
#include "AppContext.h"
#include "OutputSize.h"
#include "Buckets.h"
#include "CrashLog.h"
#include "FrameTimes.h"
#include "Measures.h"
#include "Grey.h"
#include "ImageInfo.h"
#include "MemoryCheck.h"
#include "RemoteHost.h"
#include "PhotoEdits.h"
#include "RedEyes.h"
#include "Report.h"
#include "TwoPasses.h"
#include "AiUse.h"

#include "Pickers.h"
#include "Progress.h"
#include "ResultNames.h"
#include "Ultra.h"

#include <shlobj.h>

#include <atomic>
#include <charconv>
#include <filesystem>
#include <random>
#include <system_error>
#include <thread>

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        // The tiles of a setting; "Fitted to the picture" can get the whole picture in one pass instead (TileChooser).
        srup_tiling JobTiling(Tiling t)
        {
            return t == Tiling::Grid1024 ? SRUP_TILING_GRID1024 : t == Tiling::Fitted896 ? SRUP_TILING_FITTED : SRUP_TILING_AREA;
        }

        char const* TilingRecordName(srup_tiling t) // as the engine records it
        {
            return t == SRUP_TILING_WHOLE ? "whole" : t == SRUP_TILING_GRID1024 ? "grid1024" : t == SRUP_TILING_FITTED ? "fitted-896-1152" : "fitted-area-2";
        }

        bool OnePass(EngineJob const& job) { return job.Grid().tiling == SRUP_TILING_WHOLE; }

        // A tile's cost against a 1024 x 1024 tile, by the mean area of a plan's tiles: the measured seconds per tile are kept per
        // 1024 x 1024 tile (what every earlier version measured).
        double TileAreaFactor(srup_grid const& g)
        {
            return g.tile_count > 0 && g.tile_pixels > 0 ? double(g.tile_pixels) / g.tile_count / (1024.0 * 1024.0) : 1.0;
        }

        std::wstring FileNameOf(std::wstring const& path)
        {
            size_t slash = path.find_last_of(L"\\/");
            return slash == std::wstring::npos ? path : path.substr(slash + 1);
        }

        std::string Number(double v)
        {
            char buf[32];
            auto r = std::to_chars(buf, buf + sizeof(buf), v);
            return std::string(buf, r.ptr);
        }

        char const* SharpenKey(SharpenMethod m)
        {
            switch (m)
            {
            case SharpenMethod::Unsharp: return "unsharp_mask";
            case SharpenMethod::Deconvolution: return "deconvolution";
            case SharpenMethod::HighPass: return "high_pass";
            case SharpenMethod::Wavelet: return "wavelet";
            default: return "bilateral";
            }
        }

        char const* ResizeKey(ResizeMode m)
        {
            switch (m)
            {
            case ResizeMode::Width: return "width";
            case ResizeMode::Height: return "height";
            case ResizeMode::WidthAndHeight: return "width_and_height";
            case ResizeMode::LongestSide: return "longest_side";
            case ResizeMode::ShortestSide: return "shortest_side";
            case ResizeMode::Auto: return "auto";
            case ResizeMode::TrueSize: return "true_size";
            default: return "none";
            }
        }

        std::string Pair(uint32_t a, uint32_t b) { return "[" + std::to_string(a) + ", " + std::to_string(b) + "]"; }

        // The application's options in the record (engine API section 5: its own JSON object, stored as given).
        // `input`: the first pass's, when there are several.
        std::string OptionsJson(UpscaleOptions const& o, PixelSize input, InputPlan const* plan, std::string const& toneJson,
                                std::string const& colorJson, std::string const& colorizeJson, PixelSize back, EngineJob const* first, bool evenBlur, std::string const& sizeJson, std::string const& touchJson,
                                std::string const& facesJson, std::string const& eyesJson, std::string const& sizedJson)
        {
            bool const automatic = o.resize.mode == ResizeMode::Auto && plan && plan->automatic;
            std::string j = "{\"fidelity\": " + Number(o.fidelity) + ", \"sharpen\": {\"amount\": " +
                            Number(automatic ? 0.0 : o.sharpen) + ", \"method\": \"" + SharpenKey(o.sharpenMethod) + "\"}, \"color_fix\": \"" +
                            (o.colorFix == ColorFix::Wavelet ? "wavelet" : o.colorFix == ColorFix::AdaIN ? "adain" : "none") + "\"" +
                            (touchJson.empty() ? std::string() : ", \"touch_up\": " + touchJson) +
                            (facesJson.empty() ? std::string() : ", \"small_faces\": " + facesJson) +
                            (eyesJson.empty() ? std::string() : ", \"red_eye\": " + eyesJson) +
                            (toneJson.empty() ? std::string() : ", \"tone\": " + toneJson) + ", \"color_restore\": " +
                            colorJson + (colorizeJson.empty() ? std::string() : ", \"colorize\": " + colorizeJson) +
                            (back.w == 0 ? std::string()
                                         : ", \"resize_back\": {\"width\": " + std::to_string(back.w) + ", \"height\": " + std::to_string(back.h) + "}") +
                            (sizeJson.empty() ? std::string() : ", " + sizeJson) +
                            // 16x: what came before the upscale the record tells of (its "upscale" has the second pass)
                            (first ? ", \"first_pass\": {\"scale\": 4, \"creativity\": " + std::to_string(o.creativity) + ", \"blur\": " + Number(kBetweenBlur) +
                                         (first && !evenBlur ? ", \"blur_follows_photo\": true" : "") +
                                         ", \"tiling\": \"" + TilingRecordName(first->Grid().tiling) + "\"" +
                                         (first->UpscaleAdapter().empty() ? std::string() : ", \"adapter\": \"" + first->UpscaleAdapter() + "\"") + "}"
                                   : std::string()) +
                            (EarlierPasses(o) == 0 ? std::string()
                                                   : ", \"passes\": {\"count\": " + std::to_string(EarlierPasses(o) + 1) +
                                                         ", \"resize_between\": " + (o.passesResize ? "true" : "false") + "}") +
                            (sizedJson.empty() ? std::string() : ", " + sizedJson) + ", \"resize\": {\"mode\": \"" +
                            ResizeKey(o.resize.mode) + "\"";
            if (automatic) return j.substr(0, j.rfind("\"mode\"")) + AutoRecordFields(o.buckets, *plan) + "}}";
            if (o.resize.mode == ResizeMode::TrueSize)
            {
                if (o.resize.keep > 0) j += ", \"keep\": " + Number(o.resize.keep); // set by hand
            }
            else if (o.resize.mode != ResizeMode::None && o.resize.mode != ResizeMode::Auto)
            {
                auto const& r = o.resize;
                j += ", \"width\": " + std::to_string(r.width) + ", \"height\": " + std::to_string(r.height) + ", \"fit\": \"" +
                     (r.fit == FitMode::Stretch ? "stretch" : r.fit == FitMode::Crop ? "crop" : "proportional") + "\", \"condition\": \"" +
                     (r.condition == ResizeCondition::Always ? "always" : r.condition == ResizeCondition::OnlyIfSmaller ? "only_if_smaller" : "only_if_larger") +
                     "\", \"result_width\": " + std::to_string(input.w) + ", \"result_height\": " + std::to_string(input.h);
            }
            return j + "}}";
        }

        // The most pixels a side of a file of this type can have; 0: more than any result.
        int64_t LongestSide(OutputFormat f) { return f == OutputFormat::Webp ? 16383 : f == OutputFormat::Jpeg ? 65535 : 0; }

        std::wstring TypeTooSmall(OutputFormat f, int64_t most, PixelSize saved)
        {
            return std::wstring(StrF(L"ErrorTypeTooSmall", {f == OutputFormat::Webp ? L"WebP" : L"JPEG", std::to_wstring(most), std::to_wstring(saved.w),
                                                            std::to_wstring(saved.h)}));
        }

        bool UltraKey(std::wstring const& key) { return key.find(L"|ultra") != std::wstring::npos; } // (JobKeyBase)
        bool FileExists(std::wstring const& path) { return GetFileAttributesW(path.c_str()) != INVALID_FILE_ATTRIBUTES; }

        std::wstring Duration(double seconds)
        {
            long const s = std::max(1L, std::lround(seconds));
            if (s < 60) return std::to_wstring(s) + L" s";
            if (s < 3600) return std::to_wstring(s / 60) + L" min " + std::to_wstring(s % 60) + L" s";
            return std::to_wstring(s / 3600) + L" h " + std::to_wstring((s % 3600) / 60) + L" min";
        }

        // The engine's tile plan for the settings' overlap.
        bool GridFor(PixelSize input, int32_t scale, srup_tiling tiling, srup_grid& g)
        {
            auto const& s = Ctx().settings;
            g = {};
            g.size = sizeof(g);
            if (!Ctx().engine.srup_grid_compute_ex || input.w == 0) return false;
            return Ctx().engine.srup_grid_compute_ex(int32_t(input.w), int32_t(input.h), scale, s.overlap, tiling, &g) == SRUP_OK;
        }

        // Of the last pass of Ultra upscale.
        bool FinerGrid(InputPlan const& plan, srup_grid& g)
        {
            g = {};
            g.size = sizeof(g);
            return Ctx().engine.srup_grid_compute_finer &&
                   Ctx().engine.srup_grid_compute_finer(int32_t(plan.modelOutput.w), int32_t(plan.modelOutput.h), plan.shrink, Ctx().settings.overlap, &g) == SRUP_OK;
        }
    }

    // The tiles a picture gets (Settings, Advanced), as far as that is known: with Flash, one pass only once the model is loaded.
    // A video is always made in fitted tiles.
    srup_tiling MainWindow::TilingFor(PixelSize input, int32_t scale, bool video) const
    {
        Tiling const t = Ctx().settings.tiling;
        if (video) return SRUP_TILING_AREA;
        return t == Tiling::Fitted && m_engine ? m_engine->Chooser()->Choose(int32_t(input.w), int32_t(input.h), scale) : JobTiling(t);
    }

    // Other programs hold so much of the graphics memory that a picture is made in tiles instead of one pass: only the log says so.
    void MainWindow::NoteTilesInstead(std::string const& text)
    {
        OutputDebugStringA(("SRUpscale: " + text + "\n").c_str());
        LogCrashNote(text); // nothing while the log is off
    }

    // The same when a pass has failed for it: this picture, and larger ones, are made in tiles for now.
    // JobWaits is true then; the second job of 16x is only planned again, to be made anew (MakeSecond).
    bool MainWindow::TilesInstead(uint64_t id, EngineError const& e)
    {
        auto const it = m_work.find(id);
        if (e.status != SRUP_E_DEVICE_OUT_OF_MEMORY || e.pass || it == m_work.end() || !it->second.job) return false;
        ItemWork& w = it->second;
        std::shared_ptr<EngineJob> const job = FirstWaits(w) ? w.first : w.job;
        if (!OnePass(*job) || !job->Chooser() || job->TilesDone() > 0) return false;
        m_engine->Chooser()->NoRoomFor(job->Grid());
        if (EngineError none; w.first && job == w.job)
        {
            auto const planned = EngineJob::Planned(w.first, none, nullptr, w.pass.scale);
            if (!planned) return false;
            w.job = planned;
        }
        NoteTilesInstead("One pass needs " + to_string(FormatBytes(e.neededBytes)) + " of graphics memory, " + to_string(FormatBytes(e.freeBytes)) +
                         " is free: the picture is made in tiles.");
        return true;
    }

    // ---- jobs --------------------------------------------------------------------------------------------------

    bool MainWindow::IsVideo(uint64_t id) const
    {
        auto const& items = m_queue.Items();
        return std::any_of(items.begin(), items.end(), [&](QueueItem const& q) { return q.id == id && q.kind == ItemKind::Video; });
    }

    // Everything that makes the tiles: a change means a new job (UI design 5.3; engine API section 2).
    std::wstring MainWindow::JobKey(uint64_t id) const { return JobKey(id, InEffect(id)); }

    std::wstring MainWindow::JobKey(uint64_t id, UpscaleOptions const& o) const { return JobKeyBase(id, o) + TouchPart(id, o); }

    std::wstring MainWindow::JobKeyBase(uint64_t id) const { return JobKeyBase(id, InEffect(id)); }

    std::wstring MainWindow::JobKeyBase(uint64_t id, UpscaleOptions const& o) const
    {
        auto const& s = Ctx().settings;
        auto const& r = o.resize;
        bool const video = IsVideo(id);
        bool const automatic = r.mode == ResizeMode::Auto;
        // The tiles that come of the setting: the first two entries differ only with Flash, and a video has its own.
        ModelFile const* const model = SelectedModel();
        bool const same = video || (s.tiling == Tiling::FittedTiles && !(model && model->info.variant == SRUP_VARIANT_FLASH));
        Tiling const tiling = same ? Tiling::Fitted : s.tiling;
        // Auto: the scale comes from each picture's placement and the mode has its own Creativity.
        std::wstring k = s.model + L"|" + (automatic ? std::wstring(L"a") : std::to_wstring(o.twice && !video ? 16 : o.scale)) + (o.evenBlur && !video ? L" even|" : L"|") +
                         std::to_wstring(automatic ? o.buckets.creativity : o.creativity) + L"|" + std::to_wstring(EngineStochastic() ? o.seed : 0) + L"|" +
                         std::to_wstring(s.overlap) + L"|" + std::to_wstring(int(tiling)) + L"|" + std::to_wstring(int(JobAttention())) + L"|" + (s.int8Fused ? L"f" : L"d") + L"|" +
                         std::to_wstring(int(r.mode)) + L"|v" + std::to_wstring(int(s.vaePrecision));
        auto const& items = m_queue.Items();
        if (video && std::any_of(items.begin(), items.end(), [&](QueueItem const& q) { return q.id == id && q.video.jobOwnTones; })) k += L"|own";
        if (ActiveVae().info.vae_layout == SRUP_VAE_TAEF1) k += L"|taef1"; // Fast VAE: other pixels than the VAE's
        if (automatic)
        {
            auto const& b = o.buckets;
            k += L"," + std::to_wstring(int(b.trainer)) + L"," + std::to_wstring(b.resolution) + L"," + std::to_wstring(int(b.tooSmall)) + L"," +
                 std::to_wstring(b.minimumTier) + L"," + std::to_wstring(int(b.faithful)) + L"," + std::to_wstring(b.slider);
        }
        else if (r.mode == ResizeMode::TrueSize) k += L"," + std::to_wstring(r.keep) + ChainPart(id, o); // (what is measured follows from the photo)
        else if (r.mode != ResizeMode::None)
            k += L"," + std::to_wstring(r.width) + L"," + std::to_wstring(r.height) + L"," + std::to_wstring(int(r.fit)) + L"," +
                 std::to_wstring(int(r.condition));
        // Several passes, with the Color fix that each of them gets.
        if (int32_t const earlier = video ? 0 : EarlierPasses(o); earlier > 0)
            k += L"|passes " + std::to_wstring(earlier + 1) + (o.passesResize ? L"r," : L",") + std::to_wstring(int(o.colorFix));
        if (o.redEye && !video) k += L"|eyes"; // the photo without its red eyes
        // Recover tones: the upscale is of the photo healed as far as the sliders say. Not for videos (VideoFrameOptions).
        if (Adapters::Entry const* const tone = ToneAdapter(o); tone && !video)
            k += L"|t" + std::wstring(to_hstring(tone->info.id)) + L"," + std::to_wstring(o.toneHighlights) + L"," + std::to_wstring(o.toneShadows);
        // A paid result that is not saved yet is of the colour photo, that step left out: the choice of colours does not make it another.
        if (!video && HoldsRented(id))
            if (auto const w = m_work.find(id); w != m_work.end() && SameButColors(w->second.base, k))
                return w->second.base;
        // A guided colorizer: the upscale is of the photo's black-and-white copy, whichever adapter colours it then; in Auto only of
        // a photo that needs it.
        if (Adapters::Entry const* const painter = video ? nullptr : PainterIn(o)) // the same, and its colours are in the tiles
            k += L"|paint " + std::wstring(to_hstring(painter->info.id)) + (o.colorRestore == ColorRestoreMode::Always ? L"" : L"?") + L"," +
                 std::wstring(to_hstring(TileAdapter() ? TileAdapter()->info.id : "")) + L"," + std::wstring(to_hstring(ColorInputKey(o.colorInput)));
        if (!video && GuidedIn(o)) k += o.colorRestore == ColorRestoreMode::Always ? L"|grey" : L"|grey?";
        // A still of a video (MainWindow.Player.cpp): each frame is a picture of its own.
        if (m_stillPts != kNoPts && m_playerItem != 0 && m_playerItem == id)
        {
            k += L"|frame " + std::to_wstring(m_stillPts);
            // made as the video's job makes its frames: at the video's size, with the model loaded
            for (QueueItem const& item : m_queue.Items())
                if (item.id == id && item.kind == ItemKind::Video) k += L"|video " + std::to_wstring(int(item.video.mode)) + L"|" + m_loadedModel;
        }
        if (o.ultra) k += L"|ultra"; // the last entry (FirstBase)
        return k;
    }

    UpscaleOptions MainWindow::StillOptions(uint64_t id) const
    {
        UpscaleOptions o = InEffect(id);
        if (o.resize.mode == ResizeMode::Auto || IsVideo(id)) o.twice = false, o.passes = 1;
        return o;
    }

    srup_attention MainWindow::JobAttention() const
    {
        auto const& s = Ctx().settings;
        return s.int8Attention ? SRUP_ATTENTION_INT8 : s.flashAttention ? SRUP_ATTENTION_FLASH2 : SRUP_ATTENTION_MEA;
    }

    // The settings of a job, as they are now; with a seed of -1 each call draws one.
    srup_job_settings MainWindow::JobSettingsNow(UpscaleOptions const& options) const
    {
        auto const& s = Ctx().settings;
        srup_job_settings js{};
        Ctx().engine.srup_job_settings_init(&js);
        js.scale = options.scale;
        bool const automatic = options.resize.mode == ResizeMode::Auto;
        js.creativity = automatic ? options.buckets.creativity : options.creativity;
        js.overlap = s.overlap;
        js.tiling = JobTiling(s.tiling);
        js.attention = JobAttention();
        int64_t seed = EngineStochastic() ? options.seed : 0; // a fixed value when the seed changes no pixels
        if (seed < 0)
        {
            // -1: a new seed for each upscale of a file, drawn once for all its tiles and recorded (UI design 3.3).
            static std::mt19937_64 rng{std::random_device{}()};
            seed = static_cast<int64_t>(rng() % 4294967296ull);
        }
        js.seed = seed;
        return js;
    }

    // Makes the job of a file for the current settings, off the UI thread: the image read by the engine (orientation,
    // sRGB, the file's hash), the pre-resize, the job. `then` runs on the UI thread with true when the job is there.
    void MainWindow::PrepareJob(uint64_t id, std::function<void(bool)> then)
    {
        QueueItem* item = m_queue.Find(id);
        if (!item || !m_engine)
        {
            if (then) then(false);
            return;
        }
        if (SwitchVersion(id)) // made before with these settings
        {
            SyncAfter();
            UpdateSeedUsed();
            UpdateSmallFacesUi();
            UpdateTouchUi(); // with Auto its scale is known again (RedrawOff)
        }
        if (item->kind == ItemKind::Picture && !m_sizeById.contains(id) && InEffect(id).scaleAuto) return ReadSizeFirst(id, std::move(then));
        std::wstring const key = JobKey(id);
        ItemWork& w = m_work[id];
        if (w.job && w.key == key)
        {
            if (then) then(true);
            return;
        }
        if (w.skipped && w.key == key && !w.preparing)
        {
            if (then) then(false);
            return;
        }
        if (item->kind == ItemKind::Video && !w.source)
        {
            // A still of a video (MainWindow.Player.cpp): the frame shown, as the viewer has it, is the source.
            if (id == m_playerItem && m_stillPts != kNoPts && m_imageId == id && m_image && !m_image->levels.empty())
            {
                HostImage const& frame = m_image->levels[0];
                EngineError error;
                w.source = EngineImageFromPixels(Ctx().engine, int32_t(frame.w), int32_t(frame.h), SRUP_FORMAT_BGRA8, frame.px.get(), frame.stride, error);
            }
            if (!w.source)
            {
                if (then) then(false);
                return;
            }
        }
        w.skipped = false;
        if (then) w.waiters.push_back(std::move(then));
        std::wstring const base = JobKeyBase(id);
        UpscaleOptions const now = InEffect(id);
        if (w.preparing && (w.preparingKey == base || Chained(w.preparingKey, id, now) == base)) return;
        w.preparing = true;
        w.preparingKey = base;
        w.error.clear();

        auto const& s = Ctx().settings;
        srup_job_settings js = JobSettingsNow(now);
        if (Twice(id) || now.ultra) js.scale = 4; // of 16x, and of Ultra upscale, this is the first pass
        if (item->kind == ItemKind::Video) js.tiling = SRUP_TILING_AREA;
        js.own_tones = item->kind == ItemKind::Video && item->video.jobOwnTones;
        std::shared_ptr<TileChooser> const chooser = s.tiling == Tiling::Fitted && item->kind == ItemKind::Picture ? m_engine->Chooser() : nullptr;
        EngineImage source = item->kind == ItemKind::Picture ? w.file : w.source;
        // A still of a video: the engine's input, scale and timestep as the video's job has them (VideoBackend::PrepareStill).
        std::shared_ptr<StillRequest> still;
        if (item->kind == ItemKind::Video && m_videoBackend && id == m_playerItem && m_stillPts != kNoPts && m_imageId == id && m_image &&
            !m_image->levels.empty())
            if (auto f = m_videoFacts.find(id); f != m_videoFacts.end())
                still = std::make_shared<StillRequest>(StillRequest{m_videoBackend, f->second, item->video.mode, VideoCreativity(), m_loadedModel, m_image});
        // A video's still is made as its job makes the frame, or not at all: never as a picture at the Stills scale.
        std::wstring const videoStillFailed = item->kind == ItemKind::Video ? std::wstring(Str(L"VideoStillFailed")) : std::wstring();
        // Restore colors: the estimates are made here too, from the picture the engine upscales, when the mode is on:
        // every model's, so that a change of model needs no new one.
        // A video's still: none of the Stills group's operations (OptionsFor), so no colour estimates either.
        // The settings' own: a job there may be is for others.
        UpscaleOptions const options = item->kind == ItemKind::Video ? VideoFrameOptions(now) : now;
        std::shared_ptr<ColorModels const> colorModels = options.colorRestore != ColorRestoreMode::Never ? m_colorModels : nullptr;
        int32_t const colorThreads = Ctx().settings.threadCount;
        // Recover tones: the job is made of the picture as it is, and anew once the adapter's pass is there (HealJob).
        Adapters::Entry const* const tone = item->kind == ItemKind::Picture ? ToneAdapter(options) : nullptr;
        std::string const toneId = tone ? tone->info.id : std::string();
        // Colorize: the black-and-white measure whenever the mode is on, and the selected colorizer's chroma; with Recover
        // tones on that comes later, from the picture healed (EnsureColorEstimate).
        std::string const colorizeId = options.colorRestore != ColorRestoreMode::Never && !tone ? SelectedColorizer() : std::string();
        int32_t const colorizeDevice = ColorizeDevice();
        // A guided colorizer: the job is of the picture's black-and-white copy, when it is to get the colours.
        bool const guided = GuidedIn(options) != nullptr;
        // Or its colours painted before the upscale, whose tiles then run with an adapter of their own (MainWindow.Paint.cpp).
        Adapters::Entry const* const painter = item->kind == ItemKind::Picture ? PainterIn(options) : nullptr;
        std::string const paintId = painter ? painter->info.id : std::string();
        bool const paintsGreyOnly = painter && painter->GreyOnly();
        // It is for every photo in Auto too: one that draws photos anew was chosen for that, and one shown without its colours needs them.
        bool const paintsAll = painter && (RedrawsPhoto(painter->info) || (options.colorInput == ColorInput::BlackAndWhite && !paintsGreyOnly));
        std::optional<srup_adapter_info> const tiles = painter && TileAdapter() ? std::optional(TileAdapter()->info) : std::nullopt;
        PrepareRequest request{true, item->path, source, js, options, colorModels, colorThreads, m_colorizers, colorizeId, colorizeDevice, toneId, guided, paintId,
                               paintsGreyOnly, tiles, still, videoStillFailed, chooser, paintsAll};
        request.known = MeasureOf(id);
        w.earlier = nullptr; // those of a preparation for other settings stop
        if (int32_t const earlier = EarlierPasses(options); earlier > 0)
        {
            w.earlier = std::make_shared<EarlierRun>();
            w.earlier->passes = earlier + 1;
            request.stop = w.earlier->stop;
            request.runEarlier = EarlierRunner(id, request.stop);
            if (s.saveAutomatically) request.savedAs = s.outputFormat;
        }
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, uint64_t id, std::wstring key,
           PrepareRequest request) -> fire_and_forget {
            co_await resume_background();
            Prepared made;
            try
            {
                made = PreparePicture(request);
            }
            catch (...) // no memory: this file only
            {
                made = {};
                made.error = CaughtError();
            }
            dispatcher.TryEnqueue([weak, id, key, options = request.options, made = std::move(made)] {
                if (auto self = weak.get()) self->OnJobPrepared(id, key, options, made);
            });
        }(get_weak(), DispatcherQueue(), id, base, std::move(request));
    }

    // ---- several passes (Sizes.h: EarlierPasses) ---------------------------------------------------------------

    // The passes before the last one are part of preparing a picture in a run: their result takes the place of the engine's input, and all
    // that follows (the touch-up, the colours, the small faces, Sharpen, the file) is done with the last pass, as it is with a single one.
    // This gives the preparing thread the way to the engine, which is asked from the UI thread: the function runs a job and waits for it.
    std::function<EngineError(std::shared_ptr<EngineJob> const&, int32_t, int32_t)> MainWindow::EarlierRunner(uint64_t id,
                                                                                                               std::shared_ptr<std::atomic<bool>> const& stop)
    {
        struct Call
        {
            std::promise<EngineError> result; // goes unanswered when the window or the engine closes: the waiting thread is told so
            uint64_t request = 0;             // UI thread
        };
        return [weak = get_weak(), dispatcher = DispatcherQueue(), id, stop](std::shared_ptr<EngineJob> const& job, int32_t pass, int32_t tilesBefore) {
            EngineError cancelled;
            cancelled.status = SRUP_CANCELLED;
            auto call = std::make_shared<Call>();
            std::future<EngineError> result = call->result.get_future();
            std::weak_ptr<Call> const asked = call;
            bool const posted = dispatcher.TryEnqueue([weak, id, stop, job, pass, tilesBefore, call] {
                auto self = weak.get();
                if (!self || self->m_closing || !self->m_engine || *stop) return;
                Engine::RunCallbacks callbacks;
                callbacks.tile = [weak, id, stop, job, tilesBefore](srup_tile_result const&) {
                    if (auto self = weak.get(); self && !self->m_closing && !*stop) self->OnEarlierTiles(id, tilesBefore + job->TilesDone());
                };
                callbacks.done = [call](EngineError const& e) { call->result.set_value(e); };
                if (auto const w = self->m_work.find(id); w != self->m_work.end() && w->second.earlier) w->second.earlier->pass = pass;
                self->OnEarlierTiles(id, tilesBefore);
                call->request = self->m_engine->Run({job, {}, nullptr, Ctx().settings.tilePipeline, L""}, std::move(callbacks));
            });
            call.reset(); // from here on only who answers holds it
            if (!posted) return cancelled;
            while (result.wait_for(std::chrono::milliseconds(50)) != std::future_status::ready)
            {
                if (!*stop) continue;
                dispatcher.TryEnqueue([weak, asked] {
                    auto const running = asked.lock();
                    if (auto self = weak.get(); self && self->m_engine && running && running->request) self->m_engine->Cancel(running->request);
                });
                return cancelled;
            }
            try
            {
                return result.get();
            }
            catch (std::future_error const&)
            {
                return cancelled;
            }
        };
    }

    void MainWindow::OnEarlierTiles(uint64_t id, int32_t done)
    {
        QueueItem* const item = m_queue.Find(id);
        if (!item || item->state != ItemState::Decoding) return;
        item->tileDone = std::min(done, item->tileCount);
        RefreshRow(id);
        UpdateRunProgress();
    }

    // The input of the last pass, from that of the first; any thread, blocking. nullptr: `error`, also SRUP_CANCELLED.
    EngineImage MainWindow::RunEarlierPasses(PrepareRequest const& request, PixelSize source, EngineImage input, int32_t& tiles, EngineError& error)
    {
        EngineApi const& api = Ctx().engine;
        UpscaleOptions const& o = request.options;
        int32_t const earlier = EarlierPasses(o);
        PixelSize const first{uint32_t(api.srup_image_width(input.get())), uint32_t(api.srup_image_height(input.get()))};
        PixelSize const last = PassInput(first, earlier, o), result = Upscaled(last, request.js.scale);
        auto const refuse = [&](std::wstring const& why) {
            error = {};
            error.status = SRUP_E_INVALID_ARGUMENT; // this file's own: the run goes on
            error.message = ToUtf8(why);
            return nullptr;
        };
        // What cannot end well is told before the work, not after it: the plan, the memory of this PC, the file type.
        srup_grid g{};
        g.size = sizeof(g);
        srup_tiling const tiling = request.chooser ? request.chooser->Choose(int32_t(last.w), int32_t(last.h), request.js.scale) : srup_tiling(request.js.tiling);
        error = CaptureError(api, api.srup_grid_compute_ex(int32_t(last.w), int32_t(last.h), request.js.scale, request.js.overlap, tiling, &g));
        if (!error.Ok()) return nullptr;
        if (uint64_t const needed = MemoryOf(g), has = ReadHostMemory().total; has && needed > has)
            return refuse(std::wstring(StrF(L"ErrorPassesMemory", {std::to_wstring(result.w), std::to_wstring(result.h), FormatBytes(needed), FormatBytes(has)})));
        if (request.savedAs)
        {
            PixelSize const saved = o.output.mode == OutputMode::Original ? OriginalSize(source, o.resize)
                                    : o.output.Numbered() ? OutputOf(source, o.resize, o.output, last, request.js.scale) : result;
            if (int64_t const most = LongestSide(*request.savedAs); most && int64_t(std::max(saved.w, saved.h)) > most)
                return refuse(TypeTooSmall(*request.savedAs, most, saved));
        }
        try
        {
            for (int32_t pass = 0; pass < earlier; ++pass)
            {
                std::shared_ptr<EngineJob> job;
                for (;;)
                {
                    job = EngineJob::Create(api, input, request.js, error, nullptr, request.chooser);
                    if (!job) return nullptr;
                    error = request.runEarlier(job, pass + 1, tiles);
                    // One pass for the whole picture did not fit on the card after all: in tiles, as in TilesInstead.
                    if (error.status != SRUP_E_DEVICE_OUT_OF_MEMORY || !request.chooser || !OnePass(*job) || job->TilesDone() > 0) break;
                    request.chooser->NoRoomFor(job->Grid());
                }
                if (!error.Ok()) return nullptr;
                if (job->TilesDone() != job->Grid().tile_count) // (a run that ends well has them all)
                {
                    error.status = SRUP_E_INTERNAL;
                    error.message = "a pass is not complete";
                    return nullptr;
                }
                tiles += job->Grid().tile_count;
                int32_t w = job->Grid().output_width, h = job->Grid().output_height;
                // Color fix belongs to each pass, or what the model shifts would add up; all else comes once, at the end.
                PostOptions post;
                post.colorFix = o.colorFix;
                if (post.colorFix == ColorFix::AdaIN) post.stats = MeasureColorStats(*job);
                std::vector<uint8_t> rgb;
                error = ComposeResult(*job, post, rgb);
                if (!error.Ok()) return nullptr;
                job.reset(); // its tiles, before the next one's
                if (PixelSize const next = PassInput(first, pass + 1, o); next != PixelSize{uint32_t(w), uint32_t(h)})
                {
                    rgb = ResizeRgb8(rgb.data(), w, h, {0, 0, double(w), double(h)}, int32_t(next.w), int32_t(next.h));
                    w = int32_t(next.w), h = int32_t(next.h);
                }
                input = EngineImageFromPixels(api, w, h, SRUP_FORMAT_RGB8, rgb.data(), size_t(w) * 3, error);
                if (!input) return nullptr;
                if (*request.stop)
                {
                    error.status = SRUP_CANCELLED;
                    return nullptr;
                }
            }
        }
        catch (std::exception const&) // bad_alloc, or length_error
        {
            error = {};
            error.status = SRUP_E_HOST_OUT_OF_MEMORY;
            error.message = ToUtf8(Str(L"ErrorNoHostMemory"));
            return nullptr;
        }
        return input;
    }

    // Reads a picture and makes the engine's input of it, and with `withJob` the job; any thread, blocking.
    MainWindow::Prepared MainWindow::PreparePicture(PrepareRequest request)
    {
        std::wstring const& path = request.path;
        EngineImage& source = request.source;
        srup_job_settings& js = request.js;
        UpscaleOptions const& options = request.options;
        std::shared_ptr<ColorModels const> const& colorModels = request.colorModels;
        std::shared_ptr<Colorizers> const& colorizers = request.colorizers;
        std::string const& colorizeId = request.colorizeId;
        std::string const& toneId = request.toneId;
        std::string paintId = request.paintId;
        std::optional<srup_adapter_info> const& tiles = request.tiles;
        std::shared_ptr<StillRequest> const& still = request.still;
        std::wstring const& videoStillFailed = request.videoStillFailed;
        ResizeSettings const& resize = options.resize;
        EngineApi const& api = Ctx().engine;
        EngineError error;
        if (!source) source = LoadEngineImage(api, path, error);
        EngineImage const file = source;
        // Red eye removal comes before all else: what is resized, edited and upscaled is a photo without them.
        int32_t redEyes = -1;
        if (source && options.redEye && !request.still && request.videoStillFailed.empty())
        {
            int32_t const w = api.srup_image_width(source.get()), h = api.srup_image_height(source.get());
            uint8_t const* const rgb = api.srup_image_rgb8(source.get());
            std::vector<RedEye> eyes;
            auto const net = Faces()->Net();
            redEyes = net && FindRedEyes(*net, rgb, w, h, eyes) ? int32_t(eyes.size()) : -2;
            if (!eyes.empty())
            {
                std::vector<uint8_t> pixels(rgb, rgb + size_t(w) * h * 3);
                FixRedEyes(pixels.data(), w, h, eyes);
                source = EngineImageFromPixels(api, w, h, SRUP_FORMAT_RGB8, pixels.data(), size_t(w) * 3, error);
            }
        }
        EngineImage input;
        std::shared_ptr<EngineJob> job;
        std::shared_ptr<AutoPrepared> automatic;
        std::shared_ptr<TrueSized> sized;
        VideoStillPlan stillPlan;
        std::string stillError;
        HostImage const* frame = still ? &still->image->levels[0] : nullptr;
        std::shared_ptr<ColorEstimates> colors;
        double residue = -1;
        std::optional<BwMeasure> measured;
        bool greyed = false;
        int32_t earlierTiles = 0;
        bool earlierFailed = false;
        // The job of a picture, from its `input`: what the colours need to know of it comes first.
        auto const makeJob = [&] {
            if (!input) return;
            if (options.colorRestore != ColorRestoreMode::Never || !toneId.empty())
            {
                int32_t const iw = api.srup_image_width(input.get()), ih = api.srup_image_height(input.get());
                if (!automatic) measured = MeasureBlackAndWhite(api.srup_image_rgb8(input.get()), iw, ih, size_t(iw) * 3);
                residue = automatic ? automatic->bw.residue : measured->residue;
            }
            if (colorModels)
            {
                colors = std::make_shared<ColorEstimates>();
                colorModels->PredictAll(input.get(), request.colorThreads, *colors);
            }
            ColorModels::Entry const* const detector = colors ? colorModels->Detector() : nullptr;
            bool const wanted = request.paintsAll ||
                                PaintWeight(options.colorRestore, residue, detector ? FindEstimate(*colors, detector->id) : nullptr, request.paintsGreyOnly) > 0;
            greyed = request.guided && wanted;
            if (!wanted) paintId.clear();
            else if (!paintId.empty() && tiles && (tiles->scales & (js.scale == 1 ? SRUP_SCALE_X1 : js.scale == 2 ? SRUP_SCALE_X2 : SRUP_SCALE_X4)))
                std::copy(std::begin(tiles->id), std::end(tiles->id), js.upscale_adapter);
            if (!request.withJob) return;
            InputEdits edits;
            edits.grey = greyed;
            EngineImage seen;
            try
            {
                seen = EditedInput(api, SourceOf(api, source, input, options, automatic ? automatic->measures : PictureMeasures{}, automatic ? automatic->alpha : nullptr),
                                   edits, error);
            }
            catch (std::bad_alloc const&)
            {
                error.status = SRUP_E_HOST_OUT_OF_MEMORY;
                error.message = ToUtf8(Str(L"ErrorNoHostMemory"));
            }
            if (seen) job = EngineJob::Create(api, seen, js, error, nullptr, request.chooser);
            if (job) job->SetEdited(edits.Any());
        };
        if (source && still &&
            still->backend->PrepareStill(still->facts, still->mode, still->creativity, still->transformer, frame->px.get(), int32_t(frame->w),
                                         int32_t(frame->h), frame->stride, stillPlan, stillError))
        {
            input = EngineImageFromPixels(api, stillPlan.width, stillPlan.height, SRUP_FORMAT_RGB8, stillPlan.rgb.data(), size_t(stillPlan.width) * 3, error);
            js.scale = stillPlan.scale;
            js.creativity = still->creativity;
            js.timestep = stillPlan.timestep;
            if (input && request.withJob) job = EngineJob::Create(api, input, js, error);
        }
        else if (!videoStillFailed.empty())
        {
            error.message = winrt::to_string(videoStillFailed) + (stillError.empty() ? std::string() : " " + stillError);
            OutputDebugStringA(("SRUpscale: video still not made: " + error.message + "\n").c_str());
        }
        else if (source && resize.mode == ResizeMode::Auto)
        {
            // Auto (training buckets), all on this worker thread: transparency over white, the black-and-white
            // measurement, the placement, the print-screen score and (for a source at least as large as its
            // bucket) detail and grain, the recipe, the crop and reduction to its input in one step, the job.
            automatic = std::make_shared<AutoPrepared>();
            int32_t const sw = api.srup_image_width(source.get()), sh = api.srup_image_height(source.get());
            PixelSize const size{uint32_t(sw), uint32_t(sh)};
            automatic->sourceSize = size;
            uint8_t const* rgb = api.srup_image_rgb8(source.get());
            std::vector<uint8_t> flattened;
            uint32_t aw = 0, ah = 0;
            std::vector<uint8_t> alpha;
            if (ReadAlpha(path, aw, ah, alpha) && aw == size.w && ah == size.h)
            {
                flattened.assign(rgb, rgb + size_t(sw) * sh * 3);
                OverWhite(flattened.data(), alpha.data(), alpha.size());
                rgb = flattened.data();
                automatic->alpha = std::make_shared<std::vector<uint8_t> const>(std::move(alpha));
            }
            automatic->bw = MeasureBlackAndWhite(rgb, sw, sh, size_t(sw) * 3);
            InputPlan const placed = PlanInput(size, options);
            if (!placed.skipped)
                automatic->measures = MeasurePicture(rgb, sw, sh, size_t(sw) * 3, placed.placement.crop, placed.placement.bucket);
            automatic->plan = PlanInput(size, options, automatic->measures);
            InputPlan const& plan = automatic->plan;
            if (plan.skipped) automatic->skipped = true;
            else
            {
                CropBox const& box = plan.placement.crop;
                if (plan.input.w == uint32_t(box.width) && plan.input.h == uint32_t(box.height) && box.left == 0 && box.top == 0 &&
                    plan.input == size && flattened.empty())
                    input = source;
                else
                {
                    auto const pixels = ResampleBox8(rgb, sw, sh, size_t(sw) * 3, 3, box, int32_t(plan.input.w), int32_t(plan.input.h));
                    input = EngineImageFromPixels(api, int32_t(plan.input.w), int32_t(plan.input.h), SRUP_FORMAT_RGB8, pixels.data(),
                                                  size_t(plan.input.w) * 3, error);
                }
                js.scale = plan.scale;
                makeJob();
            }
        }
        else if (source)
        {
            PixelSize const size{uint32_t(api.srup_image_width(source.get())), uint32_t(api.srup_image_height(source.get()))};
            PixelSize in = PreResize(size, resize);
            SourceRect const region = SourceRegion(size, resize);
            if (resize.mode == ResizeMode::TrueSize)
            {
                sized = std::make_shared<TrueSized>();
                if (request.known || MeasureInto(file, sized->measure, error))
                {
                    if (request.known) sized->measure = *request.known;
                    UpscaleOptions const passes = options.ultra ? BeforeUltra(options) : options;
                    sized->plan = PlanTrueSize(size, passes.scale, sized->measure, resize.keep / 100, {}, TrueSizeAim(size, passes.scale, passes.output));
                    in = sized->plan.input;
                    if (sized->plan.Active()) js.scale = 4; // the first pass
                }
                else sized = nullptr;
            }
            if (resize.mode == ResizeMode::TrueSize && !sized) {} // no memory: this file fails
            else if (in == size && region.x == 0 && region.y == 0 && region.w == size.w && region.h == size.h) input = source;
            else
            {
                // The size box goes to 65536: a size there is no memory for fails this file, not the program.
                try
                {
                    auto const pixels = ResizeRgb8(api.srup_image_rgb8(source.get()), int32_t(size.w), int32_t(size.h), region, int32_t(in.w), int32_t(in.h));
                    input = EngineImageFromPixels(api, int32_t(in.w), int32_t(in.h), SRUP_FORMAT_RGB8, pixels.data(), size_t(in.w) * 3, error);
                }
                catch (std::exception const&) // bad_alloc, or length_error
                {
                    error.status = SRUP_E_HOST_OUT_OF_MEMORY;
                    error.message = ToUtf8(Str(L"ErrorNoHostMemory"));
                }
            }
            if (input && request.withJob && request.runEarlier)
            {
                input = RunEarlierPasses(request, size, input, earlierTiles, error);
                earlierFailed = !input;
            }
            makeJob();
        }
        bool const ready = request.withJob ? job != nullptr : input != nullptr;
        std::shared_ptr<ColorizePrepared> colorize;
        if ((options.colorRestore != ColorRestoreMode::Never || !toneId.empty()) && ready)
        {
            colorize = std::make_shared<ColorizePrepared>();
            colorize->toneId = toneId;
            colorize->greyed = greyed;
            colorize->paintId = paintId;
            colorize->residue = residue;
            colorize->measured = measured;
            if (colorizers && !colorizeId.empty())
                if (ChromaMap chroma = colorizers->Predict(colorizeId, request.colorizeDevice, input.get())) colorize->chroma.emplace(colorizeId, std::move(chroma));
        }
        std::shared_ptr<EngineJob> first;
        SecondPass pass; // of 16x
        if (sized && sized->plan.second) pass = {sized->plan.second, sized->plan.blur, sized->plan.timestep};
        std::shared_ptr<EngineJob> middle;
        if (job && !automatic && (options.twice || options.ultra || (sized && sized->plan.second))) // this is the first pass's
        {
            Version passes;
            passes.options = options;
            passes.pass = pass;
            if (sized) passes.sized = sized->plan;
            if (!PlanPasses(passes, job, error)) passes = {};
            first = passes.first, middle = passes.middle, job = passes.job;
        }
        return Prepared{std::move(source), std::move(input), std::move(job), std::move(first), js, std::move(error), std::move(automatic), std::move(colors),
                        std::move(colorize), earlierTiles, earlierFailed, request.stop && *request.stop, file, redEyes, std::move(sized), pass, std::move(middle)};
    }

    // What was made of a picture, into its work: the job, or in Auto why there is none.
    // `key`: JobKeyBase(), the touch-up comes to it here. `rented`: an imported result, which has none (TouchHeld).
    void MainWindow::TakePrepared(ItemWork& w, uint64_t id, std::wstring const& key, UpscaleOptions const& options, Prepared const& p, bool rented)
    {
        w.automatic = p.automatic != nullptr;
        w.skipped = p.automatic && p.automatic->skipped;
        if (p.automatic)
        {
            w.sourceSize = p.automatic->sourceSize;
            w.plan = p.automatic->plan;
            w.bw = p.automatic->bw;
            w.measures = p.automatic->measures;
            w.alpha = p.automatic->alpha;
        }
        if (w.skipped)
        {
            w.error = StrF(L"SkippedTooSmall", {std::to_wstring(p.automatic->plan.placement.tier)});
            w.base = key;
            w.key = key + TouchPart(id, options); // what the settings make of it: a later Prepare with the same settings answers at once
            w.job.reset(); // DropStaleJobs left the one of a cancelled run: it was made for other settings, not for this key
            w.first.reset();
            w.middle.reset();
            w.middleBefore.reset();
            w.firstView.reset();
            w.input.reset();
        }
        if (p.job)
        {
            w.input = p.input;
            w.job = p.job;
            w.first = p.first;
            w.middle = p.middle;
            w.middleBefore = nullptr;
            w.pass = p.pass;
            w.sized = p.sized ? p.sized->plan : TrueSizePlan{};
            w.earlierTiles = p.earlierTiles;
            w.firstView = nullptr;
            w.second = nullptr;
            w.secondFailed = false;
            w.toneId = p.colorize ? p.colorize->toneId : std::string();
            w.greyed = p.colorize && p.colorize->greyed;
            w.paintId = p.colorize ? p.colorize->paintId : std::string();
            w.toned = nullptr;
            w.painted = nullptr;
            w.touched = nullptr;
            w.strokesOf = nullptr;
            w.thingsIn.clear();
            w.strengthIn = -1;
            w.strokesIn.clear();
            w.touchPicture = nullptr;
            w.light = std::make_shared<PhotoLight>();
            w.healing = nullptr;
            w.healFailed = false;
            w.before = nullptr;
            w.base = Chained(key, id, options); // the photo is measured now
            w.redrawn = nullptr; // (of the job before; what was drawn is in the store)
            w.soft = nullptr;
            w.softLook = nullptr;
            w.secondOf = nullptr;
            w.redrawMaking = nullptr;
            w.redrawFailed.reset();
            w.family = p.job->Id();
            w.seed = p.js.seed;
            w.options = options;
            if (rented)
            {
                w.touch = nullptr;
                w.strength = -1;
                w.strokesId.clear();
                w.key = w.base;
            }
            else TakeTouch(id, w);
            w.colors = p.colors ? *p.colors : ColorEstimates{}; // belong to this input
            w.chroma = p.colorize ? p.colorize->chroma : ChromaMaps{};
            w.parts.clear();
            w.colorDeclined.clear();
            // The overlay and the fields are the input's: another scale or Creativity keeps them.
            if (w.overlayInput && !SamePixels(Ctx().engine, w.overlayInput, p.input))
            {
                w.overlay.clear();
                w.overlayInput = nullptr;
                w.overlayAsked.clear();
                w.overlayPending = false;
                w.fields.clear();
                w.plain = nullptr;
                w.unpainted = nullptr, w.unpaintedOf = nullptr, w.grays = nullptr, w.graysOf = nullptr;
                w.passDeclined.clear();
                StopColoring([id](ColorRun const& c) { return c.pass && c.item == id; });
            }
            w.bwResidue = p.colorize ? p.colorize->residue : -1.0;
            w.measured = p.colorize ? p.colorize->measured : std::nullopt;
            w.rented = rented;
            w.redEyes = p.redEyes;
            w.colorLeftOut.clear(); // the import of a remote result sets these after this
            w.leftOut = {};
            w.fileOfRun = {};
        }
    }

    void MainWindow::OnJobPrepared(uint64_t id, std::wstring const& key, UpscaleOptions const& options, Prepared const& made)
    {
        if (m_closing) return;
        auto it = m_work.find(id);
        QueueItem* item = m_queue.Find(id);
        if (it == m_work.end() || !item) return; // removed meanwhile
        ItemWork& w = it->second;
        // A still of a video was given its source by the player: one made for another frame is not kept.
        if (made.source && (item->kind == ItemKind::Picture || w.preparingKey == key)) w.source = made.source, w.file = made.file;
        if (made.source && item->kind == ItemKind::Picture)
            if (PixelSize& size = m_sizeById[id]; size.w == 0)
                size = {uint32_t(Ctx().engine.srup_image_width(made.source.get())), uint32_t(Ctx().engine.srup_image_height(made.source.get()))};
        if (made.sized) m_trueSizes[id] = made.sized->measure; // the photo's, whatever the settings are now
        if (!w.preparing || w.preparingKey != key || made.stopped) return; // settings changed meanwhile: another preparation runs; or the run has ended
        w.preparing = false;
        w.earlier = nullptr;
        w.earlierFailed = made.earlierFailed ? made.error : EngineError{};
        auto waiters = std::move(w.waiters);
        w.waiters.clear();
        if (EngineJob const* const job = made.first ? made.first.get() : made.job.get(); job && job->Crowded())
            NoteTilesInstead("Other programs hold too much graphics memory for one pass: the picture is made in tiles.");
        bool const ok = made.job != nullptr;
        TakePrepared(w, id, key, options, made);
        if (ok)
        {
            TakeAnswer(id, w);
            item->tileCount = TileCount(w);
            item->tileDone = TilesHeld(w);
        }
        else if (!w.skipped)
        {
            w.error = made.error.message.empty() ? std::wstring(Str(L"ErrorUnreadable")) : std::wstring(to_hstring(made.error.message));
        }
        if (!ok && options.resize.mode == ResizeMode::TrueSize && !MeasureOf(id)) m_unmeasured = id;
        if ((made.sized || m_unmeasured == id) && id == m_current) UpdateSizesText(); // and the viewer's shape, by which the tiles are chosen
        for (auto& fn : waiters)
            if (fn) fn(ok);
        // A video's still: the shown size follows its job's output before its first tile is composed.
        if (ok && id == m_current && item->kind == ItemKind::Video) UpdateViewerGeometry();
        if (ok && id == m_current)
        {
            TrimVersions(); // now it is known what this one takes
            SyncAfter();
            UpdateSeedUsed();
        }
        if (id == m_current) UpdateSmallFacesUi(); // its scale, and the faces of a result that was opened again
        if (w.automatic && id == m_current)
        {
            UpdateSizesText(); // the measured recipe and the model's output of this picture, or why it is skipped
            UpdateTouchUi();   // its scale is known now: whether Restore has Soft
        }
    }

    // With a seed of -1 the seed drawn for the shown file is given under the box, so that a result can be repeated
    // (UI design 3.3). It belongs to the file's tiles: gone with them.
    void MainWindow::UpdateSeedUsed()
    {
        auto it = m_work.find(m_current);
        bool const show = EngineStochastic() && Ctx().settings.options.seed < 0 && it != m_work.end() && it->second.job;
        if (show) SeedUsedText().Text(StrF(L"SeedUsed", {std::to_wstring(it->second.seed)}));
        SeedUsedText().Visibility(show ? Visibility::Visible : Visibility::Collapsed);
    }

    // The job of a file, with all that is of it and not of its input.
    void MainWindow::DropJob(ItemWork& w)
    {
        w.job.reset();
        w.first.reset();
        w.firstView.reset();
        w.healing.reset();
        w.second.reset();
        w.before.reset();
        w.middle.reset();
        w.middleBefore.reset();
        w.input.reset();
        w.touchPicture.reset();
        w.redrawn.reset();
        w.soft.reset();
        w.softLook.reset();
        w.secondOf.reset();
        w.redrawMaking.reset();
        w.chroma.clear(); // an adapter's is as large as the result
        w.parts.clear();
        w.rented = false;
        w.colorLeftOut.clear();
        w.leftOut = {};
        w.fileOfRun = {};
    }

    // Drops the jobs that no longer match the settings, except a file in progress: their tiles cannot be used again. The
    // picture shown keeps its own for a while, among its earlier versions.
    void MainWindow::DropStaleJobs(bool keepDone)
    {
        SwitchVersion(m_current);
        TrimVersions(); // the setting itself may be another
        for (auto& [id, w] : m_work)
        {
            if (id == m_runItem && m_running) continue;
            if (HoldsRented(id)) continue; // paid for and not saved: with the settings of before it is there again
            if (keepDone && w.job && w.job->TilesDone() == w.job->Grid().tile_count)
                if (QueueItem const* const item = m_queue.Find(id); item && (item->state == ItemState::Finished || item->state == ItemState::Failed)) continue;
            if (w.job && w.key != JobKey(id)) DropJob(w);
        }
        NoteLostResults();
        StopColoring([this](ColorRun const& c) {
            auto it = m_work.find(c.item);
            if (it == m_work.end()) return true;
            // A pass is the input's, not the job's (OnJobPrepared sees to another input); a Save as that waits for it is over.
            return FirstJob(it->second) != c.job && (!c.pass || !c.waiters.empty());
        });
        DropStaleRedraws();
    }

    // ---- Upscale and Cancel ------------------------------------------------------------------------------------

    void MainWindow::OnUpscaleClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_remoteRunning)
        {
            // The first click makes "Destroy now" of the button: a double click is not two answers.
            if (m_remoteStopping && std::chrono::steady_clock::now() - m_remoteStopAt < std::chrono::seconds(1)) return;
            StopRemoteRun();
            if (m_split) CancelRun(); // a shared run: this PC's part too
            return;
        }
        if (m_running) CancelRun();
        else if (m_videoRunning) StopVideo(); // what is in hand is written; Continue goes on from there
        else if (ColoringWaited()) CancelColoring(); // Save as or Copy waits for the colours
        else StartRun();
    }

    void MainWindow::OnAcceleratorCancel(Input::KeyboardAccelerator const&, Input::KeyboardAcceleratorInvokedEventArgs const& e)
    {
        if (m_gesture.Drawing() || ActiveTool() == ViewTool::Pick) // the stroke under the pointer, or the eyedropper, and nothing else
        {
            e.Handled(true);
            if (m_gesture.Drawing()) DropStroke();
            else LeavePicker();
            return;
        }
        if (DropFills()) // a click that waits for its object
        {
            e.Handled(true);
            UpdateTouchUi();
            return;
        }
        if (Input::FocusManager::GetFocusedElement(Content().XamlRoot()).try_as<TextBox>()) return; // Esc puts the field's text back
        if (m_remoteRunning) return; // too easy to hit: a rented GPU is destroyed with the button only
        bool const preview = !m_running && !m_videoRunning && (PreviewUnderWay() || RedrawComes());
        bool const waited = ColoringWaited();
        if (!m_running && !m_videoRunning && m_colorings.empty() && !waited && !preview) return;
        e.Handled(true);
        if (m_running) CancelRun();
        else if (m_videoRunning) StopVideo();
        else
        {
            if (!m_colorings.empty() || waited) CancelColoring();
            if (preview) HoldPreview();
        }
    }

    // Every waiting file (UI design 3.4); with none waiting, the file shown again (a new, numbered result). `answer`: to the
    // question whether paid results may be replaced, after which this starts anew.
    void MainWindow::StartRun(RunAnswer const& answer)
    {
        if (OtherRun() || m_remoteAsking) return;
        bool const rent = Ctx().settings.remote.upscaleOn != UpscaleOn::ThisPc, both = Ctx().settings.remote.upscaleOn == UpscaleOn::Both;
        EndEdits(); // before anything asks which photos are to run
        // Videos run after the pictures (MainWindow.Video.cpp); with no picture waiting, at once.
        auto const waits = [this](QueueItem const& item) { return WaitsForRun(item, TouchToRun(item)); };
        bool const picturesWaiting = !answer.again.empty() || std::any_of(m_queue.Items().begin(), m_queue.Items().end(), waits);
        if (!picturesWaiting && AnyVideoToRun())
        {
            if (rent) ShowMessage(Str(L"RemoteVideosHere"), InfoBarSeverity::Informational);
            StartVideoRun(0, rent);
            return;
        }
        if (!m_engine)
        {
            ShowMessage(m_engineProblem.empty() ? Str(L"MsgNoEngineYet") : m_engineProblem, InfoBarSeverity::Error);
            return;
        }
        auto const modelMissing = [this] {
            if (SelectedModel() && !m_catalog.vae.path.empty()) return false;
            ShowMessage(Str(SelectedModel() ? L"NoVaeMessage" : L"MsgNoModelToRun"), InfoBarSeverity::Warning);
            return true;
        };
        // A result from a rented GPU that is only in memory needs no model to be saved: then asked for what is left (SaveKept).
        bool const kept = HeldPaid();
        if ((!rent || both) && !kept && modelMissing()) return;
        std::vector<uint64_t> ids;
        for (auto const& item : m_queue.Items())
            if (waits(item)) ids.push_back(item.id);
        for (uint64_t id : answer.again)
            if (QueueItem const* const item = m_queue.Find(id); item && !item->viewOnly && item->kind == ItemKind::Picture && item->state != ItemState::Saving &&
                                                                std::find(ids.begin(), ids.end(), id) == ids.end())
                ids.push_back(id);
        // Not while its result is still being written (after a Cancel): the two writes would go to the same file.
        if (QueueItem const* current = m_queue.Find(m_current); ids.empty() && !answer.given && current && !CurrentViewOnly() &&
                                                                current->kind == ItemKind::Picture && current->state != ItemState::Saving)
            ids.push_back(m_current);
        for (uint64_t const id : ids) // the user asks once more
            if (auto const w = m_work.find(id); w != m_work.end() && w->second.soft) SoftRetry(*w->second.soft);
        if (ids.empty())
        {
            if (!answer.given) ShowMessage(Str(L"MsgNothingToUpscale"), InfoBarSeverity::Informational);
            return;
        }
        // Copy of the folder tree: results already there are done (resume), taken names are not upscaled, and a copy
        // that would land in a source tree stops the run before anything happens.
        std::wstring treeNotice;
        if (!rent) for (uint64_t const id : ids) m_ultraDone.erase(id); // Upscale is the upscale without it, and that is shown then
        std::set<uint64_t> treeDone = answer.treeDone;
        m_treeSources.reset();
        if (Ctx().settings.outputLocation == OutputLocation::TreeCopy && Ctx().settings.saveAutomatically)
        {
            if (!PlanTreeCopyRun(ids, treeNotice, treeDone)) return;
            if (ids.empty())
            {
                RefreshQueueRows();
                UpdateQueueSummary();
                ShowMessage(hstring(treeNotice), InfoBarSeverity::Informational);
                return;
            }
        }
        // A paid result of other settings, only in memory: not lost without a word. Without a model for a run here nothing is
        // replaced, and what can be saved is.
        if (PaidKeys paid = PaidOfOtherSettings(ids); !AgreedToLose(answer.replace, paid) && (rent || (SelectedModel() && !m_catalog.vae.path.empty())))
        {
            RunAnswer next;
            next.again = answer.again;
            next.treeDone = std::move(treeDone);
            AskToReplace(std::move(paid), std::move(next), std::move(treeNotice));
            return;
        }
        SaveKept(ids);
        if (ids.empty()) // only paid results: no run follows that would start the videos
        {
            if (AnyVideoToRun()) StartVideoRun(0, true);
            return;
        }
        if (kept && (!rent || both) && modelMissing()) return;
        if (rent)
        {
            StartRemoteRun(std::move(ids), std::move(treeNotice), answer.replace);
            return;
        }
        m_engine->Chooser()->Forget(); // one pass is tried again: the memory may be free by now
        BeginRun(std::move(ids), treeNotice);
    }

    void MainWindow::BeginRun(std::vector<uint64_t> ids, std::wstring const& treeNotice)
    {
        StopPreview();
        m_previewHeld.clear();
        DropStaleJobs();
        if (ids.size() > 1 || ids.front() != m_current) DropVersions(); // the memory is the run's
        MessageBar().IsOpen(false);
        if (!treeNotice.empty()) ShowMessage(hstring(treeNotice), InfoBarSeverity::Informational);
        m_split.reset(); // nothing of an earlier run
        BeginHere(std::move(ids));
    }

    // The run on this PC: of all pictures, or of the first of its share (m_split), to which others come as it goes on.
    void MainWindow::BeginHere(std::vector<uint64_t> ids)
    {
        m_running = true;
        ++m_runGeneration;
        m_runIds = std::move(ids);
        m_pipeline.Start(m_runIds);
        m_pipeline.HoldOpen(m_split != nullptr);
        m_runWrites.clear();
        m_runItem = 0;
        m_runSkipped = 0;
        m_writesFailed = 0;
        m_reportsFailed.clear();
        m_scanNote.clear();
        m_reportSkipped.clear();
        if (m_writesPending.empty()) m_reserved.clear(); // a cancelled run's results still being written keep their names
        m_runStart = std::chrono::steady_clock::now();
        // A paid result goes only when the model is there: until then the run can fail or be cancelled with nothing made.
        bool const loaded = m_modelState == ModelState::Loaded && SamePath(m_loadedModel, Ctx().settings.model);
        if (m_split) m_split->loaded = loaded;
        RunItemsWait(false);
        if (loaded) RunItemsWait(true);
        SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED); // the PC stays awake during a run (UI design 9)
        ReadRunSizes();
        MeasureRun(true);
        RefreshQueueRows();
        UpdateQueueSummary();
        UpdateModelUi();
        UpdateRunProgress();

        uint64_t const generation = m_runGeneration;
        if (loaded)
        {
            PumpRun();
            return;
        }
        // Ejected or not loaded yet: Upscale loads the model first (UI design 3.2).
        if (!m_split) RunStatusText().Text(Str(L"RunStatusLoading"));
        LoadSelectedModel([this, generation](bool ok) {
            if (!m_running || generation != m_runGeneration) return;
            if (ok)
            {
                if (m_split) m_split->loaded = true;
                RunItemsWait(true);
                PumpRun();
            }
            else FinishRun(false, true); // nothing ran: the model did not load
        });
    }

    // The files of the run wait for their turn: those that have a paid result, which goes with this, or the others.
    void MainWindow::RunItemsWait(bool paid)
    {
        for (uint64_t id : m_runIds)
        {
            if (HeldPaid(id) != paid) continue;
            DropPaid(id); // the engine does not go on here with a job of a rented GPU: it is saved already, or for other settings
            if (QueueItem* item = m_queue.Find(id))
            {
                item->state = ItemState::Waiting;
                item->error.clear();
                item->doneEarlier = false;
                if (item->tileCount == 0 || !m_work.count(id) || !m_work[id].job)
                {
                    auto known = m_sizeById.find(id);
                    item->tileCount = known == m_sizeById.end() ? 0 : PlannedTiles(id, known->second);
                    item->tileDone = 0;
                }
                if (paid) RefreshRow(id);
            }
        }
    }

    bool MainWindow::TreeCopyRefused(std::vector<uint64_t> const& ids)
    {
        auto const& s = Ctx().settings;
        // Every source tree of the run, each once: no copy may land in any of them.
        std::vector<std::wstring> roots;
        for (uint64_t id : ids)
        {
            QueueItem const* item = m_queue.Find(id);
            if (!item || item->pasted) continue;
            std::wstring root = SourceRootOf(*item);
            if (std::none_of(roots.begin(), roots.end(), [&](std::wstring const& r) { return SamePath(r, root); })) roots.push_back(std::move(root));
        }
        TreeCopyRefusal const refusal = CheckTreeCopy(roots, s);
        if (refusal.problem != TreeCopyProblem::None)
        {
            hstring text;
            switch (refusal.problem)
            {
            case TreeCopyProblem::NoFolderName: text = StrF(L"TreeCopyRefusedNoName", {refusal.sourceRoot}); break;
            case TreeCopyProblem::Same: text = StrF(L"TreeCopyRefusedSame", {refusal.sourceRoot, refusal.copyRoot}); break;
            case TreeCopyProblem::Inside: text = StrF(L"TreeCopyRefusedInside", {refusal.sourceRoot, refusal.copyRoot, refusal.otherRoot}); break;
            default: text = StrF(L"TreeCopyRefusedContains", {refusal.sourceRoot, refusal.copyRoot, refusal.otherRoot}); break;
            }
            ShowMessage(text, InfoBarSeverity::Error);
            return true;
        }
        return false;
    }

    bool MainWindow::PlanTreeCopyRun(std::vector<uint64_t>& ids, std::wstring& notice, std::set<uint64_t>& done)
    {
        auto const& s = Ctx().settings;
        if (TreeCopyRefused(ids)) return false;
        m_treeSources = std::make_unique<FolderFiles>(m_extensions);
        FolderFiles targets;
        std::set<uint64_t> again; // their results there have another touch-up
        for (uint64_t id : ids)
            if (QueueItem const* item = m_queue.Find(id); item && TouchDiffers(*item)) again.insert(id);
        std::vector<TreeCopyStep> const steps = PlanTreeCopy(m_queue.Items(), ids, s, *m_treeSources, targets, again);
        std::set<uint64_t> notRun;
        std::vector<std::pair<uint64_t, std::vector<std::wstring>>> fill;
        size_t taken = 0;
        for (auto const& step : steps)
        {
            QueueItem* item = m_queue.Find(step.id);
            if (!item || step.action == TreeCopyAction::Run) continue;
            // A paid result that is not saved: as done it would be given up. With its settings the run saves it, or says why not.
            bool const paid = step.action == TreeCopyAction::Done && HeldPaid(step.id);
            if (paid && PaidStands(step.id)) continue;
            notRun.insert(step.id);
            if (paid) done.insert(step.id); // for the settings as they are; it keeps its result
            else if (step.action == TreeCopyAction::Done)
            {
                // A photo touched up since then has a later result beside that one, with a number: its row stays with it.
                std::filesystem::path const own(item->outputPath), first(step.target);
                bool const later = !item->outputPath.empty() && !SamePath(item->outputPath, step.target) &&
                                   SamePath(own.parent_path().wstring(), first.parent_path().wstring()) && FileExists(item->outputPath);
                if (!later)
                {
                    item->outputPath = step.target;
                    item->doneEarlier = true;
                    item->resultKey.clear();
                    item->tileDone = item->tileCount = 0;
                }
                item->state = ItemState::Saved;
                item->error.clear();
                if (!step.missingSidecars.empty()) fill.emplace_back(step.id, step.missingSidecars);
                done.insert(step.id);
            }
            else
            {
                // Same folder: the other file's name says it; across folders (two trees merged under one chosen
                // folder) its path does.
                std::filesystem::path const first(step.firstSource), mine(item->path);
                std::wstring const who = SamePath(first.parent_path().wstring(), mine.parent_path().wstring()) ? first.filename().wstring() : step.firstSource;
                item->state = ItemState::Failed;
                item->error = StrF(L"ErrorSameResultName", {who, FileNameOf(step.target)});
                ++taken;
            }
        }
        ids.erase(std::remove_if(ids.begin(), ids.end(), [&](uint64_t id) { return notRun.count(id) != 0; }), ids.end());
        if (!done.empty()) notice = ids.empty() ? std::wstring(StrF(L"MsgTreeCopyAllDone", {std::to_wstring(done.size())}))
                                                : std::wstring(StrF(L"MsgTreeCopyResumed", {std::to_wstring(done.size())}));
        if (taken > 0)
        {
            if (!notice.empty()) notice += L" ";
            notice += StrF(L"MsgTreeCopyTaken", {std::to_wstring(taken)});
        }
        if (!fill.empty()) CopySidecarsLater(std::move(fill));
        return true;
    }

    // Where the results of pasted pictures go; empty: Windows does not say.
    static std::wstring PicturesFolder()
    {
#if SRUP_WINDOW_TESTS
        wchar_t test[MAX_PATH]{};
        if (DWORD const n = GetEnvironmentVariableW(L"SRUP_TEST_PICTURES", test, MAX_PATH); n && n < MAX_PATH) return test;
#endif
        PWSTR pictures = nullptr;
        std::wstring const folder = SUCCEEDED(SHGetKnownFolderPath(FOLDERID_Pictures, 0, nullptr, &pictures)) ? pictures : L"";
        CoTaskMemFree(pictures);
        return folder;
    }

    // Where an automatic save goes: the copy of the folder tree (not numbered), or beside the image or in the
    // output folder (numbered, never over an existing file). A pasted picture has only a temporary folder of its own, so its result goes to Pictures
    // unless an output folder is set; empty: there is none.
    std::wstring MainWindow::ResultPathFor(QueueItem const& item, std::set<std::wstring>& reserved, bool ultra) const
    {
        auto const& s = Ctx().settings;
        std::wstring const tail = ultra ? kUltraName : L"";
        if (s.outputLocation == OutputLocation::TreeCopy && !item.pasted)
            if (std::wstring const target = TreeCopyTarget(item, s); !target.empty())
            {
                std::filesystem::path const at(target);
                return ultra ? (at.parent_path() / (at.stem().wstring() + tail + at.extension().wstring())).wstring() : target;
            }
        if (item.pasted)
        {
            Settings const there = SettingsForPasted(s, PicturesFolder());
            return there.outputFolder.empty() ? std::wstring() : OutputPathFor(item, there, FileExists, reserved, {}, tail);
        }
        return OutputPathFor(item, s, FileExists, reserved, {}, tail);
    }

    // The sidecars a finished picture's copy lacks (resume), copied on a worker thread.
    void MainWindow::CopySidecarsLater(std::vector<std::pair<uint64_t, std::vector<std::wstring>>> work)
    {
        std::vector<std::wstring> dirs;
        for (auto const& [id, list] : work)
        {
            QueueItem const* item = m_queue.Find(id);
            dirs.push_back(item ? std::filesystem::path(item->outputPath).parent_path().wstring() : std::wstring());
        }
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher,
           std::vector<std::pair<uint64_t, std::vector<std::wstring>>> work, std::vector<std::wstring> dirs) -> fire_and_forget {
            co_await resume_background();
            auto results = std::make_shared<std::vector<std::pair<uint64_t, SidecarCopy>>>();
            for (size_t i = 0; i < work.size(); ++i)
                if (!dirs[i].empty()) results->emplace_back(work[i].first, CopySidecars(work[i].second, dirs[i]));
            dispatcher.TryEnqueue([weak, results] {
                if (auto self = weak.get())
                    for (auto const& r : *results) self->ReportSidecars(r.first, r.second);
            });
        }(get_weak(), DispatcherQueue(), std::move(work), std::move(dirs));
    }

    // A sidecar that could not be copied is noted on its file; the result stays.
    void MainWindow::ReportSidecars(uint64_t id, SidecarCopy const& copy)
    {
        if (copy.Ok() || m_closing) return;
        QueueItem* item = m_queue.Find(id);
        if (!item || item->state != ItemState::Saved) return;
        std::wstring note;
        for (auto const& name : copy.vanished)
        {
            if (!note.empty()) note += L"; ";
            note += StrF(L"SidecarVanished", {name});
        }
        for (auto const& [name, code] : copy.failed)
        {
            if (!note.empty()) note += L"; ";
            note += StrF(L"SidecarFailed", {name, std::to_wstring(code)});
        }
        item->error = note;
        RefreshRow(id);
    }

    // Moves the run on (RunPipeline decides the order): decodes ahead while there is room, starts the next file when
    // the GPU is free, ends the run when every file is upscaled and written. Called whenever one of those changes.
    void MainWindow::PumpRun()
    {
        if (!m_running || m_closing || UltraBroken()) return;
        // With several passes a file has the card while it is prepared: none is prepared beside another.
        size_t const slots = EarlierPasses(InEffect()) > 0 ? 1 : size_t(std::max(1, Ctx().settings.filesInParallel));
        do
            for (auto const& step : m_pipeline.Pump(slots))
            {
                if (!m_running) return;
                switch (step.action)
                {
                case RunPipeline::Action::Prepare: PrepareAhead(step.id); break;
                case RunPipeline::Action::Run:
                {
                    auto it = m_work.find(step.id);
                    if (!m_queue.Find(step.id) || it == m_work.end() || !it->second.job || it->second.key != JobKey(step.id))
                    {
                        // The settings changed since it was decoded: its job again, from the kept image.
                        m_pipeline.Reprepare(step.id);
                        PrepareAhead(step.id);
                    }
                    else RunItem(step.id);
                    break;
                }
                case RunPipeline::Action::Finish: FinishRun(false); return;
                }
            }
        while (SplitTakes(slots)); // there is room for one of the rented GPU's
        UpdateRunProgress();
    }

    bool MainWindow::InFlight(uint64_t id) const { return m_running && m_pipeline.InFlight(id); }

    // Host memory (UI design 10): a saved file that is neither shown nor in flight gives back its tiles and its
    // decoded image; it is shown from its PNG.
    void MainWindow::ReleaseWork(uint64_t id)
    {
        if (id == 0 || id == m_current || id == m_previewItem || InFlight(id) || ColoringOf(id) || PassOf(id) || RedrawWaited(id)) return;
        QueueItem const* item = m_queue.Find(id);
        if (item && item->state == ItemState::Saved && !HeldPaid(id)) m_work.erase(id);
    }

    void MainWindow::PrepareAhead(uint64_t id)
    {
        if (UltraBroken()) return;
        QueueItem* item = m_queue.Find(id);
        if (!item)
        {
            m_pipeline.Prepared(id, false);
            return;
        }
        item->state = ItemState::Decoding;
        RefreshRow(id);
        uint64_t const generation = m_runGeneration;
        PrepareJob(id, [this, id, generation](bool ok) {
            // Posted: PrepareJob answers at once when the job is there already, and the pump must not be re-entered.
            DispatcherQueue().TryEnqueue([weak = get_weak(), id, generation, ok] {
                auto self = weak.get();
                if (!self || !self->m_running || generation != self->m_runGeneration) return;
                self->m_pipeline.Prepared(id, ok);
                QueueItem* item = self->m_queue.Find(id);
                if (item && item->state == ItemState::Decoding)
                {
                    if (ok) item->state = ItemState::Decoded;
                    else if (self->m_work[id].skipped)
                    {
                        // Auto: too small for the minimum tier. Not a failure: listed in the report.
                        item->state = ItemState::Skipped;
                        item->error = self->m_work[id].error;
                        item->tileCount = item->tileDone = 0;
                        ++self->m_runSkipped;
                        self->AppendReport(id, "skipped", item->error);
                        self->UpdateRunProgress();
                    }
                    else if (EngineError const e = std::exchange(self->m_work[id].earlierFailed, {}); !e.Ok())
                    {
                        if (e.status == SRUP_E_INVALID_ARGUMENT) // too large
                            self->ShowMessage(StrF(L"Msg16xFailed", {FileNameOf(item->path), std::wstring(to_hstring(e.message))}), InfoBarSeverity::Error);
                        if (self->FileFailed(*item, e)) return;
                    }
                    else
                    {
                        item->state = ItemState::Failed;
                        item->error = self->m_work[id].error;
                        self->AppendReport(id, "failed", item->error);
                        if (self->m_ultraRun == id && !item->error.empty()) // its row says nothing of it
                            self->ShowMessage(StrF(L"MsgUltraFailed", {item->error}), InfoBarSeverity::Error);
                    }
                    self->RefreshRow(id);
                }
                self->PumpRun();
            });
        });
    }

    // The sizes of the files of a run that were never shown, read from their headers on a worker thread, so that the
    // progress bar counts the tiles of the whole queue from the start.
    void MainWindow::ReadRunSizes()
    {
        std::vector<std::pair<uint64_t, std::wstring>> unknown;
        for (uint64_t id : m_runIds)
            if (!m_sizeById.count(id))
                if (QueueItem const* item = m_queue.Find(id)) unknown.emplace_back(id, item->path);
        m_runSizesPending = !unknown.empty();
        if (unknown.empty()) return;
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, std::vector<std::pair<uint64_t, std::wstring>> files,
           uint64_t generation) -> fire_and_forget {
            co_await resume_background();
            std::vector<std::pair<uint64_t, PixelSize>> sizes;
            for (auto const& [id, path] : files) sizes.emplace_back(id, ReadImageSize(path));
            dispatcher.TryEnqueue([weak, sizes = std::move(sizes), generation] {
                auto self = weak.get();
                if (!self) return;
                for (auto const& [id, size] : sizes)
                {
                    self->m_sizeById.try_emplace(id, size);
                    QueueItem* item = self->m_queue.Find(id);
                    if (item && item->tileCount == 0 && size.w) item->tileCount = self->PlannedTiles(id, size);
                }
                if (self->m_running && generation == self->m_runGeneration)
                {
                    self->m_runSizesPending = false;
                    self->UpdateRunProgress();
                }
            });
        }(get_weak(), DispatcherQueue(), std::move(unknown), m_runGeneration);
    }

    void MainWindow::RunItem(uint64_t id)
    {
        if (UltraBroken(true)) return;
        m_runItem = id;
        if (id != m_current) DropVersions(); // a file added since the run began
        QueueItem* item = m_queue.Find(id);
        ItemWork& w = m_work[id];
        if (item->state != ItemState::Running) w.begunSimple = SplitSetup(id) ? SplitSetup(id)->simple : !Ctx().settings.advanced;
        item->state = ItemState::Running;
        item->tileCount = TileCount(w);
        item->tileDone = TilesHeld(w);
        w.passFailed = {};
        if (!FitsFileType(id)) return;             // it has failed
        if ((w.first || w.earlierTiles) && !RoomForSecond(id)) return; // it waits for memory, or has failed
        if (JobWaits(w))
        {
            // Recover tones: first that pass, and the job made of the photo it heals; or the job is made again with the tiles the
            // loaded model takes. Then here again.
            WithTones(id, [this, id, generation = m_runGeneration](EngineError const& e) {
                if (!m_running || generation != m_runGeneration || m_runItem != id) return;
                if (e.Ok()) RunItem(id);
                else OnRunDone(id, generation, e);
            }, true);
            if (id == m_current) EnsureOverlay(id);
            RefreshRow(id);
            UpdateRunProgress();
            return;
        }
        SyncRedraw(id); // the small faces are looked for beside the tiles
        if (NeedsPass(id)) // the file's first steps, for the engine takes its calls in order
            StartPasses(id, [this, id, generation = m_runGeneration](EngineError const& e) {
                if (e.Ok() || !m_running || generation != m_runGeneration || m_runItem != id) return;
                auto it = m_work.find(id);
                if (it == m_work.end()) return;
                it->second.passFailed = e; // no result without it, so no more tiles either: OnRunDone says so
                if (m_runRequest) m_engine->Cancel(m_runRequest);
            }, true);
        RefreshRow(id);
        UpdateRunProgress();
        if (item->tileDone == item->tileCount)
        {
            // Every tile is there already (a preview covered the image): done, posted so the pump is not re-entered.
            DispatcherQueue().TryEnqueue([weak = get_weak(), id, generation = m_runGeneration] {
                if (auto self = weak.get()) self->OnRunDone(id, generation, {});
            });
            return;
        }
        if (id == m_current) EnsureOverlay(id); // before the tiles: the engine takes its calls in order
        m_lastTileAt = {};
        m_tilesSinceMark = 0;
        uint64_t const generation = m_runGeneration;
        Engine::RunCallbacks callbacks;
        callbacks.tile = [this, id](srup_tile_result const& t) { OnRunTile(id, t, true); };
        if (OnePass(FirstWaits(w) ? *w.first : *w.job)) callbacks.started = [this] { m_lastTileAt = std::chrono::steady_clock::now(); };
        // All tiles, nearest the middle of the view first when the file is shown (UI design 5.3).
        if (!FirstWaits(w))
        {
            callbacks.done = [this, id, generation](EngineError const& e) { OnRunDone(id, generation, e); };
            m_runRequest = m_engine->Run({w.job, TilesNearView(id, *w.job, 1), nullptr, Ctx().settings.tilePipeline, TileAdapterFile(*w.job)}, std::move(callbacks));
            return;
        }
        // 16x: the first pass, then the second one's job, made of its result with what is redrawn of that; then here again. So with every pass of Ultra upscale.
        auto make = [this, id, generation] {
            // Another model was chosen meanwhile, and what is redrawn needs the one before: the file is made again (OnRunDone), without a second pass first.
            if (auto const w = m_work.find(id); w != m_work.end() && w->second.job && RedrawOfOtherModel(id, w->second)) return OnRunDone(id, generation, {});
            MakeSecond(id, [this, id, generation](EngineError const& e) {
                if (!m_running || generation != m_runGeneration || m_runItem != id) return;
                auto it = m_work.find(id);
                if (e.Ok() && it != m_work.end() && it->second.passFailed.Ok()) RunItem(id);
                else OnRunDone(id, generation, e);
            });
        };
        auto second = [this, id, generation, make] {
            if (!RedrawLacks(id)) return make();
            WithRedraw(id, [this, id, generation, make](EngineError const& e) {
                if (!m_running || generation != m_runGeneration || m_runItem != id) return;
                if (e.Ok()) make();
                else OnRunDone(id, generation, e);
            }, true);
        };
        std::shared_ptr<EngineJob> const next = NextJob(w);
        if (Whole(*next)) return second();
        callbacks.done = [this, id, generation, second](EngineError const& e) {
            if (!e.Ok()) return OnRunDone(id, generation, e);
            if (!m_running || generation != m_runGeneration || m_runItem != id) return;
            m_runRequest = 0;
            second();
        };
        m_runRequest = m_engine->Run({next, TilesNearView(id, *next, double(w.job->Grid().output_width) / next->Grid().output_width), nullptr, Ctx().settings.tilePipeline, TileAdapterFile(*next)},
                                       std::move(callbacks));
    }

    // Every tile of a job, nearest the middle of the view first when its file is shown, or the place in it that was clicked or drawn on last; else the
    // middle of the picture.
    std::vector<int32_t> MainWindow::TilesNearView(uint64_t id, EngineJob const& job, double of) const
    {
        srup_grid const& g = job.Grid();
        std::vector<int32_t> order(size_t(g.tile_count));
        int32_t fx = g.output_width / 2, fy = g.output_height / 2;
        if (id == m_current && HasImage(m_view) && m_shownReduction > 0)
        {
            double const z = m_view.zoom * m_shownReduction;
            double x = (m_view.viewW / 2 - m_view.ox) / z, y = (m_view.viewH / 2 - m_view.oy) / z;
            if (m_previewFocusSet)
            {
                x = std::clamp(m_previewFocusX, -m_view.ox / z, (m_view.viewW - m_view.ox) / z);
                y = std::clamp(m_previewFocusY, -m_view.oy / z, (m_view.viewH - m_view.oy) / z);
            }
            fx = int32_t(x / of);
            fy = int32_t(y / of);
        }
        Ctx().engine.srup_grid_order_nearest(&g, std::clamp(fx, 0, g.output_width - 1), std::clamp(fy, 0, g.output_height - 1), order.data(), g.tile_count);
        return order;
    }

    // ---- 16x: two passes (TwoPasses.h) -------------------------------------------------------------------------

    // What the second pass's tiles for undo go by (TileStore).
    static std::wstring SecondTiles(std::wstring const& base) { return base + L"|second pass"; }

    // Whether two layers are the same drawings to be made, whatever first pass each is of (RedrawWishOf begins with that).
    static bool SameWish(RedrawLayer const* a, RedrawLayer const* b)
    {
        if (!a || !b) return a == b;
        auto const rest = [](std::wstring const& wish) { // without the job, and without the faces, which are searched for anew after each stroke
            auto const next = [&wish](size_t from) { return std::min(wish.find(L'|', from), wish.size() - 1) + 1; };
            size_t const strokes = next(0);
            size_t faces = next(strokes);
            if (std::wstring_view(wish).substr(faces).starts_with(L"as it was|")) faces = next(faces);
            return wish.substr(strokes, faces - strokes) + L"|" + wish.substr(std::min(wish.find(L'|', faces), wish.size()));
        };
        auto const &f = a->For().faces, &g = b->For().faces;
        return rest(a->For().wish) == rest(b->For().wish) &&
               (!f || !g ? f == g : f->input == g->input && std::ranges::equal(f->windows, g->windows, [](FaceWindow const& x, FaceWindow const& y) { return x.at == y.at; }));
    }

    // Makes the second pass's job of the first's finished result, on a worker thread; `then` runs on the UI thread, never
    // before this returns.
    void MainWindow::MakeSecond(uint64_t id, std::function<void(EngineError const&)> then)
    {
        auto it = m_work.find(id);
        if (it == m_work.end() || !FirstWaits(it->second) || !Whole(*NextJob(it->second)))
        {
            EngineError e;
            e.status = SRUP_CANCELLED;
            if (then) DispatcherQueue().TryEnqueue([then, e] { then(e); });
            return;
        }
        ItemWork& w = it->second;
        if (w.second)
        {
            if (then) w.second->waiters.push_back(std::move(then));
            return;
        }
        auto const making = std::make_shared<Healing>();
        making->job = NextJob(w);
        bool const ofFirst = making->job == w.first, toMiddle = ofFirst && w.middle;
        if (ofFirst) making->redrawn = w.redrawn; // (True size's own second pass has it in its tiles)
        SecondPass pass = w.pass;
        if (IsUltra(w) && !toMiddle)
        {
            srup_grid const& g = w.job->Grid();
            pass = {1, 0, 0, g.shrink, {uint32_t(g.output_width), uint32_t(g.output_height)}};
        }
        else if (w.options.twice && !w.sized.Active()) pass.follows = !w.options.evenBlur;
        BetweenOn on;
        on.card = m_softCard;
        if (m_modelState == ModelState::Loaded) on.device = ColorizeDevice(), on.releases = m_softCard ? m_softCard->Releases() : 0; // (else it does not go onto a card for this)
        on.said = std::make_shared<std::string>();
        srup_cancel* stop = nullptr;
        if (Ctx().engine.srup_cancel_create(&stop) == SRUP_OK) on.stop = {stop, Ctx().engine.srup_cancel_destroy};
        bool const sameLayer = !ofFirst || w.secondOf == w.redrawn;
        bool const colors = !(w.painted && w.painted->without); // else a black-and-white photo, whose strokes are in the look's colors
        if (then) making->waiters.push_back(std::move(then));
        w.second = {making.get(), [making, stop = on.stop, request = Ctx().engine.srup_cancel_request](Healing*) { if (stop) request(stop.get()); }}; // nobody waits for it: it stops
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, uint64_t id, std::shared_ptr<Healing> making,
           std::wstring transformer, bool shown, std::shared_ptr<EngineJob> before, std::shared_ptr<TileStore> undo, std::wstring settings, bool sameLayer, bool colors, SecondPass pass, BetweenOn on) -> fire_and_forget {
            co_await resume_background();
            EngineError e;
            std::shared_ptr<ImagePyramid> view;
            std::shared_ptr<EngineJob> const job = MakeSecondPass(making->job, transformer, shown ? &view : nullptr, e, before.get(), making->redrawn, pass, on);
            if (job && sameLayer) KeepSecondOutside(*job, *making->job, before, colors);
            TileStore::Taken const taken = job ? undo->Fill(*job, before.get(), settings) : TileStore::Taken{};
            dispatcher.TryEnqueue([weak, id, making, job, view, taken, e, said = on.said] {
                if (auto self = weak.get()) self->TouchNote("between the passes: " + *said), self->OnSecondMade(id, making, job, view, taken, e);
            });
        }(get_weak(), DispatcherQueue(), id, making, Ctx().settings.model, id == m_current, toMiddle ? w.middleBefore : w.before, id == m_current ? m_undoTiles : std::make_shared<TileStore>(),
          SecondTiles(toMiddle ? FirstBase(w) : w.base), sameLayer || (colors && SameWish(w.secondOf.get(), w.redrawn.get())), colors, pass, std::move(on));
    }

    void MainWindow::OnSecondMade(uint64_t id, std::shared_ptr<Healing> const& making, std::shared_ptr<EngineJob> const& job,
                                  std::shared_ptr<ImagePyramid const> const& view, TileStore::Taken const& taken, EngineError const& e)
    {
        if (m_closing) return;
        EngineError result = e;
        auto it = m_work.find(id);
        if (it == m_work.end() || it->second.second != making) result.status = SRUP_CANCELLED; // another scale or other settings by now
        else
        {
            ItemWork& w = it->second;
            w.second = nullptr;
            w.secondFailed = !result.Ok();
            if (result.Ok() && making->job == w.first && w.middle)
            {
                if (w.middleBefore && id == m_current) m_undoTiles->Replace(*w.middleBefore, taken, SecondTiles(FirstBase(w)));
                w.middle = job;
                w.middleBefore = nullptr;
                w.firstView = view;
                w.secondOf = making->redrawn;
            }
            else if (result.Ok())
            {
                if (w.before && id == m_current) StepAfter(*w.job, *w.before, *job, taken.before);
                if (id == m_current) m_touchLineJob = taken.before.empty() && taken.kept.empty() ? 0 : job->Id();
                w.job = job;
                w.firstView = view;
                if (making->job == w.first) w.secondOf = making->redrawn;
                if (w.before && id == m_current) m_undoTiles->Replace(*w.before, taken, SecondTiles(w.base));
                w.before = nullptr;
                TouchNote("second pass: " + std::to_string(taken.before.size()) + " tiles from the one before, " + std::to_string(taken.kept.size()) + " from undo, of " +
                          std::to_string(job->Grid().tile_count));
            }
        }
        auto const waiters = std::move(making->waiters);
        making->waiters.clear();
        if (!result.Ok() && !result.Cancelled() && result.soft && it != m_work.end() && SoftBreaks(id, making->job->Id())) // once more, of the first result without any soft part
        {
            it->second.secondFailed = false;
            if (waiters.empty()) return GoOnRedraw(id);
            return WithRedraw(id, [this, id, waiters](EngineError const& drawn) {
                auto const tell = [waiters](EngineError const& made) {
                    for (auto const& fn : waiters) fn(made);
                };
                if (drawn.Ok()) MakeSecond(id, tell);
                else tell(drawn);
            }, m_running && id == m_runItem);
        }
        if (waiters.empty() && !result.Ok() && !result.Cancelled())
            ShowMessage(result.status == SRUP_E_HOST_OUT_OF_MEMORY ? Str(L"MsgHostMemory") : StrF(L"MsgPreviewFailed", {std::wstring(to_hstring(result.message))}),
                        InfoBarSeverity::Error);
        for (auto const& fn : waiters) fn(result);
        if (result.Ok() && id == m_current)
        {
            SyncAfter();
            UpdatePreview();
            if (!m_previewRequest && !m_previewDue) ResyncComplete(id); // no tile is to come: all from undo, or no model
        }
        UpdateRunEstimate();
        UpdateUpscaleUi();
    }

    // The first pass for the picture shown: all of it, whatever part is in view, for the second is made of the whole result.
    void MainWindow::PreviewFirst(uint64_t id)
    {
        ItemWork& w = m_work[id];
        if (w.second || w.secondFailed) return;
        std::vector<int32_t> wanted = TilesNearView(id, *w.first, w.job->Grid().scale);
        std::erase_if(wanted, [&](int32_t i) { return w.first->TileDone(i); });
        if (wanted.empty())
        {
            StopPreview(false);
            if (RedrawLacks(id) && w.redrawFailed != RedrawWishOf(id)) return StepRedraw(id); // first what the second pass is to see: then here again
            MakeSecond(id); // then UpdatePreview
            return;
        }
        if (PreviewPaused()) return UpdateRunEstimate();
        RunPreview(id, w.first, std::move(wanted));
    }

    // A file of the run fails before any of the work.
    void MainWindow::RefuseItem(uint64_t id, hstring const& why)
    {
        QueueItem const* item = m_queue.Find(id);
        EngineError e;
        e.status = SRUP_E_INVALID_ARGUMENT; // this file's own: the run goes on
        e.message = to_string(why);
        ShowMessage(StrF(L"Msg16xFailed", {FileNameOf(item ? item->path : std::wstring()), std::wstring(why)}), InfoBarSeverity::Error);
        DispatcherQueue().TryEnqueue([weak = get_weak(), id, generation = m_runGeneration, e] { // posted: the pump must not be re-entered
            auto self = weak.get();
            if (!self) return;
            self->OnRunDone(id, generation, e);
            // Not shown, and nothing computed: its picture need not stay in memory.
            auto const w = self->m_work.find(id);
            if (w != self->m_work.end() && id != self->m_current && w->second.job && TilesHeld(w->second) == 0 && !self->HeldPaid(id) && !self->InFlight(id))
                self->m_work.erase(w);
        });
    }

    // Whether the file type can hold the size of the result; if not, the file fails.
    bool MainWindow::FitsFileType(uint64_t id)
    {
        ItemWork const& w = m_work[id];
        srup_grid const& g = w.job->Grid();
        QueueItem const* item = m_queue.Find(id);
        PixelSize saved{uint32_t(g.output_width), uint32_t(g.output_height)}; // the file's
        if (PixelSize const to = SavedSize(w, OptionsFor(id).output); to.w > 0) saved = to;
        if (w.automatic) saved = w.plan.result;
        int64_t const longest = std::max<int64_t>(saved.w, saved.h);
        OutputFormat const format = Ctx().settings.outputFormat;
        int64_t const most = LongestSide(format);
        if (!most || longest <= most || !Ctx().settings.saveAutomatically || !item) return true;
        RefuseItem(id, hstring(TypeTooSmall(format, most, saved)));
        return false;
    }

    // Whether a file made in two passes, or the last of several, can go on now. If its result would not fit in the memory that is free, it waits for the results
    // still being written; when that is not enough either, it fails, before any of the work.
    bool MainWindow::RoomForSecond(uint64_t id)
    {
        ItemWork& w = m_work[id];
        uint64_t const needed = MemoryToCome(w), soft = SoftToCome(id);
        auto fits = [&](bool withSoft = true) {
            HostMemory const m = ReadHostMemory();
            return !m.total || m.free >= needed + (withSoft ? soft : 0);
        };
        if (fits()) return true;
        DropVersions();
        // The file shown is done and saved: it is shown from its file when it is next looked at.
        if (QueueItem const* shown = m_queue.Find(m_current); shown && m_current != id && shown->state == ItemState::Saved && !InFlight(m_current) &&
                                                              m_current != m_previewItem && !ColoringOf(m_current) && !PassOf(m_current) && !RedrawWaited(m_current) &&
                                                              !HeldPaid(m_current))
        {
            m_work.erase(m_current);
            UpdateUpscaleUi();
        }
        if (fits()) return true;
        if (!m_writesPending.empty())
        {
            [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, uint64_t id, uint64_t generation) -> fire_and_forget {
                co_await resume_after(std::chrono::milliseconds(500));
                dispatcher.TryEnqueue([weak, id, generation] {
                    auto self = weak.get();
                    if (self && self->m_running && generation == self->m_runGeneration && self->m_runItem == id && self->m_work.count(id)) self->RunItem(id);
                });
            }(get_weak(), DispatcherQueue(), id, m_runGeneration);
            return false;
        }
        if (soft && fits(false)) return LeaveSoftOut(id), true; // no file fails for its soft parts: a line says that it has none
        if (w.first) RefuseItem(id, StrF(IsUltra(w) ? L"ErrorUltraMemory" : w.sized.Active() ? L"ErrorTrueSizeMemory" : L"Error16xMemory", {FormatBytes(needed), FormatBytes(ReadHostMemory().free)}));
        else
        {
            srup_grid const& g = w.job->Grid();
            RefuseItem(id, StrF(L"ErrorPassesMemory", {std::to_wstring(g.output_width), std::to_wstring(g.output_height), FormatBytes(needed), FormatBytes(ReadHostMemory().free)}));
        }
        return false;
    }

    // A tile stored in the job, from a run or a preview: progress, the measured time per tile, the viewer.
    // With several cards the tiles arrive out of order and in bursts; nothing here depends on their order (the count
    // comes from the job, the viewer composes the tile's own rectangle).
    void MainWindow::OnRunTile(uint64_t id, srup_tile_result const& t, bool fullRun, uint64_t job)
    {
        if (m_closing) return;
        auto const now = std::chrono::steady_clock::now();
        // The time per tile is wall time per finished tile, so it already counts the cards working side by side. It is
        // taken over one tile per card (a single card: every tile, as always), because the cards' tiles arrive close
        // together and one gap alone says little.
        QueueItem* item = m_queue.Find(id);
        auto it = m_work.find(id);
        EngineJob const* const ran = it == m_work.end() || !it->second.job ? nullptr : NextJob(it->second).get();
        // One pass is one tile, on one card, and timed from its start: there is no other to go by.
        int32_t const group = ran && OnePass(*ran) ? 1 : std::max<int32_t>(1, int32_t(m_loadedDevices.size()));
        if (++m_tilesSinceMark >= group)
        {
            // The first tile of each card in a run also allocates its scratch memory: those are not measured, the
            // clock starts when every card has delivered one.
            if (m_lastTileAt != std::chrono::steady_clock::time_point{})
            {
                double s = std::chrono::duration<double>(now - m_lastTileAt).count() / double(m_tilesSinceMark);
                if (ran) s /= TileAreaFactor(ran->Grid());
                auto& spt = Ctx().settings.secondsPerTile[SecondsPerTileKey(ran ? ran->Grid().scale : JobScale(id))];
                spt = spt > 0 ? spt * 0.7 + s * 0.3 : s;
            }
            m_lastTileAt = now;
            m_tilesSinceMark = 0;
        }
        if (item && it != m_work.end() && it->second.job)
        {
            item->tileDone = TilesHeld(it->second);
            if (fullRun && m_split) SplitProgressHere(*item);
            if (fullRun) RefreshRow(id);
        }
        if (fullRun) UpdateRunProgress();
        if (id != m_current) return;
        TrimVersions();
        TouchNote("tile " + std::to_string(t.index) + " is there");
        if (it != m_work.end() && FirstWaits(it->second)) // the first pass is not shown piece by piece (OnSecondMade)
        {
            if (it->second.before && it->second.before->Id() == job) m_afterStale.insert(t.index); // of the second pass before a stroke, as below
            return;
        }
        if (it != m_work.end() && it->second.job)
        {
            // Of the job before a stroke, whose own is still being made: it may take this tile over. Or the settings are others, perhaps for a moment.
            if (JobWaits(it->second) || it->second.key != JobKey() || LayerComes(it->second)) return void(m_afterStale.insert(t.index));
            if (!it->second.job->TileDone(t.index)) return; // it did not
        }
        if (m_afterStale.count(t.index)) return ComposeStale(id);
        if (ComposedTogether(id)) // what is around it changes with it: once no more are coming (ResyncComplete)
        {
            m_afterAgain.insert(t.index);
            m_afterAgainTiles = 0;
        }
        std::vector<srup_rect> changed{t.visible};
        if (it != m_work.end() && it->second.job && it->second.redrawn && !it->second.first) // the places that waited for this tile
            for (srup_rect const& r : it->second.redrawn->ReadyWith(*it->second.job, t.index)) changed.push_back(r);
        ComposeAfter(id, std::move(changed), true); // what is there of a job before it stays around it
    }

    void MainWindow::OnRunDone(uint64_t id, uint64_t generation, EngineError const& ended)
    {
        if (m_closing) return;
        if (generation != m_runGeneration || !m_running) return; // cancelled: the window has moved on already
        EngineError e = ended;
        if (auto w = m_work.find(id); w != m_work.end() && !w->second.passFailed.Ok()) e = std::exchange(w->second.passFailed, {});
        m_runRequest = 0;
        if (m_runItem == id) m_runItem = 0;
        QueueItem* item = m_queue.Find(id);
        if (!item)
        {
            m_pipeline.RunEnded(id, false, false);
            return PumpRun();
        }
        if (TilesInstead(id, e)) return RunItem(id);
        if (auto const w = m_work.find(id); (e.Ok() || e.touchUp) && w != m_work.end() && w->second.job && RedrawOfOtherModel(id, w->second))
        {
            // Another model was chosen while the file was under way, and what is to be redrawn of it needs the one that made it: again, as in PumpRun.
            m_pipeline.Reprepare(id);
            return PrepareAhead(id);
        }
        if (e.Ok() && NeedsPass(id))
        {
            // The pass at the file's start is not finished, or was asked for only since: then here again.
            m_runItem = id;
            StartPasses(id, [this, id, generation](EngineError const& passed) { OnRunDone(id, generation, passed); }, true);
            return;
        }
        if (e.Ok() && RedrawLacks(id))
        {
            // The strokes of the Restore brush and the small faces. Then here again, or with 16x its second pass, which is made of them.
            m_runItem = id;
            WithRedraw(id, [this, id, generation](EngineError const& drawn) {
                if (generation != m_runGeneration || !m_running || m_runItem != id) return;
                auto const made = m_work.find(id);
                if (drawn.Ok() && made != m_work.end() && made->second.job && FirstWaits(made->second)) RunItem(id);
                else OnRunDone(id, generation, drawn);
            }, true);
            UpdateRunProgress();
            return;
        }
        if (auto const w = m_work.find(id); e.Ok() && w != m_work.end() && w->second.job && FirstWaits(w->second)) return RunItem(id); // planned anew meanwhile
        if (e.Ok() && NeedsColoring(id))
        {
            // A colour adapter: the colours of the finished upscale are the file's last step. Then here again.
            m_runItem = id;
            StartColoring(id, [this, id, generation](EngineError const& colored) { OnRunDone(id, generation, colored); }, true);
            return;
        }
        if (e.Ok())
        {
            RefreshModelMemory();
            ResyncComplete(id);
            bool writing = false;
            try
            {
                writing = SaveResult(id);
            }
            catch (...) // as one that could not be written: its job stays
            {
                item->state = ItemState::Failed;
                EngineError const failed = CaughtError();
                try
                {
                    item->error = StrF(L"ErrorWrite", {std::wstring(to_hstring(failed.message))});
                    if (m_ultraRun == id) ShowMessage(hstring(item->error), InfoBarSeverity::Error); // its row is of the upscale without it (EndUltra)
                    else AppendReport(id, "failed", item->error);
                    RefreshRow(id);
                }
                catch (...) // no memory for the words
                {
                }
            }
            m_pipeline.RunEnded(id, true, writing);
            return PumpRun(); // the PNG is written behind while the next file runs
        }
        m_pipeline.RunEnded(id, false, false);
        if (!FileFailed(*item, e)) PumpRun();
    }

    // A file of the run gets no result: its row, the report and, where the card or the memory is the cause, a message and the end of the
    // run (true).
    bool MainWindow::FileFailed(QueueItem& failed, EngineError const& e)
    {
        QueueItem* const item = &failed;
        uint64_t const id = item->id;
        bool const ends = e.noModel || e.status == SRUP_E_DEVICE_LOST || e.status == SRUP_E_DEVICE_OUT_OF_MEMORY || e.status == SRUP_E_HOST_OUT_OF_MEMORY;
        bool const back = ends && SplitCanGoBack(id); // the rented GPU makes it, with all that this PC had (FinishRun)
        item->state = back ? ItemState::Waiting : ItemState::Failed;
        if (m_ultraRun == id && e.status != SRUP_E_DEVICE_OUT_OF_MEMORY && e.status != SRUP_E_HOST_OUT_OF_MEMORY && e.status != SRUP_E_DEVICE_LOST) // its row says nothing of it
            ShowMessage(StrF(L"MsgUltraFailed", {e.noModel ? std::wstring(Str(L"ErrorNoModel")) : std::wstring(to_hstring(e.message))}), InfoBarSeverity::Error);
        if (e.status == SRUP_E_DEVICE_OUT_OF_MEMORY)
        {
            item->error = Str(L"ErrorNoGraphicsMemory");
            std::wstring text = std::wstring(StrF(L"MsgRunNoMemory", {FormatBytes(e.neededBytes), FormatBytes(e.freeBytes)}));
            if (m_loadedDevices.size() > 1 && !e.message.empty()) text += L" (" + std::wstring(to_hstring(e.message)) + L")"; // names the card
            ShowMessage(hstring(text), InfoBarSeverity::Error);
        }
        else if (e.status == SRUP_E_HOST_OUT_OF_MEMORY)
        {
            item->error = Str(L"ErrorNoHostMemory");
            ShowMessage(Str(L"MsgHostMemory"), InfoBarSeverity::Error);
        }
        else item->error = e.noModel ? std::wstring(Str(L"ErrorNoModel")) : std::wstring(to_hstring(e.message));
        if (back) item->error.clear();
        else AppendReport(id, "failed", item->error);
        RefreshRow(id);
        if (ends)
        {
            if (e.status == SRUP_E_DEVICE_LOST)
            {
                m_modelState = ModelState::NotLoaded;
                m_loadedModel.clear();
                std::wstring text = std::wstring(Str(L"MsgDeviceLost"));
                if (m_loadedDevices.size() > 1 && !e.message.empty()) text += L" (" + std::wstring(to_hstring(e.message)) + L")"; // names the card
                ShowMessage(hstring(text), InfoBarSeverity::Error);
            }
            FinishRun(false, true);
            return true;
        }
        return false;
    }

    // Cancel stops at once (UI design 3.4): the window is free immediately, the file in progress keeps its tiles, a
    // PNG being written finishes in the background.
    void MainWindow::CancelRun()
    {
        if (!m_running) return;
        if (m_runRequest) m_engine->Cancel(m_runRequest);
        m_runRequest = 0;
        m_afterLoad = nullptr; // a load started by Upscale goes on: the model is wanted anyway
        if (QueueItem* item = m_queue.Find(m_runItem))
            if (item->state == ItemState::Running || item->state == ItemState::Decoding)
            {
                item->state = item->state == ItemState::Running ? ItemState::Cancelled : ItemState::Waiting;
                RefreshRow(item->id);
            }
        FinishRun(true);
    }

    void MainWindow::FinishRun(bool cancelled, bool stopped)
    {
        if (!m_running) return;
        m_running = false;
        ++m_runGeneration;
        m_runItem = 0;
        StopColoring([](ColorRun const& c) { return c.ofRun; }); // cancelled in a file's colour step
        EndRedrawOfRun();
        m_runWrites.clear();
        m_pipeline.Clear();
        // Cancelled or stopped: files decoded ahead go back to waiting (their decoded jobs stay for the next run); results
        // being written finish in the background.
        for (uint64_t runId : m_runIds)
        {
            QueueItem* const item = m_queue.Find(runId);
            bool const passes = StopEarlierPasses(runId); // nothing of them is kept
            if (passes && item) item->tileDone = 0;
            if (item && (item->state == ItemState::Decoding || item->state == ItemState::Decoded))
                item->state = passes && cancelled ? ItemState::Cancelled : ItemState::Waiting;
        }
        if (m_split)
        {
            SplitGoesBack();
            CountSplitHere();
        }
        m_runNote.clear();
        bool const ultra = m_ultraRun != 0, ultraMade = m_ultraMade;
        if (ultra) EndUltra();
        if (!m_remoteAwake) SetThreadExecutionState(ES_CONTINUOUS); // else UpdateRemoteUi sees to that
        Ctx().Save(); // the measured seconds per tile
        RefreshQueueRows();
        UpdateQueueSummary();
        UpdateModelUi();
        ShowAsNow(m_current);
        m_runSizesPending = false;
        if (cancelled) m_previewHeld = PreviewView(); // nor does a preview go on with it
        if (m_split && m_remoteRunning) // the rented GPU goes on, or is being destroyed: its end is the run's (FinishRemoteRun)
        {
            m_runIds.clear();
            UpdateUpscaleUi();
            UpdateRemoteUi();
            return;
        }
        ClearProgress();
        std::unique_ptr<Split> const split = std::move(m_split); // whose other part has ended before
        if (split) SetRemoteStatus({}, {});                      // the tooltip is the text again
        if (cancelled) RunStatusText().Text(split ? hstring(SplitEndText(*split)) : Str(L"RunStatusCancelled"));
        else
        {
            // Counted from the files themselves: written or being written, or upscaled and kept for Save as. A run
            // that stopped early (the model did not load, the graphics card was lost or full) says so.
            size_t total = 0, upscaled = 0;
            for (uint64_t runId : m_runIds)
                if (QueueItem const* item = m_queue.Find(runId); item && item->state != ItemState::Skipped)
                {
                    ++total;
                    if (HeldPaid(runId)) continue; // the model did not load: that result is an earlier one
                    if (ultra ? ultraMade : item->state == ItemState::Saving || item->state == ItemState::Saved || item->state == ItemState::Finished) ++upscaled;
                }
            hstring status = stopped            ? StrF(L"RunStatusStopped", {std::to_wstring(upscaled), std::to_wstring(total)})
                             : upscaled < total ? StrF(L"RunStatusDoneFailed", {std::to_wstring(upscaled), std::to_wstring(total)})
                                                : StrF(L"RunStatusDone", {std::to_wstring(total)});
            if (m_runSkipped) status = StrF(L"RunStatusSkipped", {std::wstring(status), std::to_wstring(m_runSkipped)});
            if (split) status = SplitEndText(*split);
            RunStatusText().Text(status);
            if (stopped || upscaled < total || split)
            {
                m_runNote = status;
                m_runNoteKey = std::to_wstring(m_current) + L"|" + JobKey();
            }
            // The taskbar button flashes when a run ends while the window is in the background (UI design 9).
            if (GetForegroundWindow() != m_hwnd)
            {
                FLASHWINFO fi{sizeof(fi), m_hwnd, FLASHW_TRAY | FLASHW_TIMERNOFG, 0, 0};
                FlashWindowEx(&fi);
            }
        }
        Announce(RunStatusText(), RunStatusText().Text());
        m_runIds.clear();
        // Not after a run that stopped without a model (not loaded, or the card lost): the videos need it too. After a
        // picture too large for the memory they run, and its message stays.
        if (!cancelled && !ultra && (!stopped || m_modelState == ModelState::Loaded) && AnyVideoToRun())
        {
            StartVideoRun(0, stopped); // the videos after the pictures
            return;
        }
        RequestPreview();
    }

    // The passes before the last one, when they are under way for a file: its preparation ends, and the next one begins anew.
    bool MainWindow::StopEarlierPasses(uint64_t id)
    {
        auto const it = m_work.find(id);
        if (it == m_work.end() || !it->second.earlier) return false;
        ItemWork& w = it->second;
        w.earlier = nullptr;
        w.preparing = false;
        w.preparingKey.clear();
        w.waiters.clear(); // of the run that ends
        return true;
    }

    // ---- Auto (training buckets) -------------------------------------------------------------------------------

    // Of the passes before the last one.
    int32_t MainWindow::EarlierTiles(PixelSize source, UpscaleOptions const& o) const
    {
        int32_t tiles = 0;
        PixelSize const first = PreResize(source, o.resize);
        for (int32_t pass = 0; pass < EarlierPasses(o); ++pass)
        {
            srup_grid g{};
            PixelSize const input = PassInput(first, pass, o);
            if (GridFor(input, o.scale, TilingFor(input, o.scale, false), g)) tiles += g.tile_count;
        }
        return tiles;
    }

    int32_t MainWindow::PlannedTiles(uint64_t id, PixelSize source) const
    {
        UpscaleOptions o = InEffect();
        o.resize.keep = o.resize.mode == ResizeMode::TrueSize && Ctx().settings.advanced ? KeepOf(id) : 0;
        if (o.scaleAuto) o.scale = ScaleFor(source, o);
        InputPlan const plan = PlanFor(id, source, o);
        if (plan.skipped || plan.input.w == 0) return 0;
        auto count = [&](PixelSize input, int32_t scale) {
            srup_grid g{};
            return GridFor(input, scale, TilingFor(input, scale, false), g) ? g.tile_count : 0;
        };
        srup_grid finer{};
        return count(plan.input, plan.scale) + (plan.second ? count(Upscaled(plan.input, 4), plan.second) : 0) + (plan.shrink && FinerGrid(plan, finer) ? finer.tile_count : 0) + EarlierTiles(source, o);
    }

    bool MainWindow::CurrentGrid(srup_grid& grid, srup_grid* first) const
    {
        if (first) *first = {};
        auto it = m_work.find(m_current);
        if (it != m_work.end() && it->second.job && it->second.key == JobKey())
        {
            grid = it->second.job->Grid();
            if (first && it->second.first) *first = it->second.first->Grid();
            return true;
        }
        auto known = m_sizeById.find(m_current);
        if (known == m_sizeById.end() || known->second.w == 0) return false;
        InputPlan const plan = PlanFor(m_current, known->second, StillOptions(m_current));
        if (plan.skipped || plan.input.w == 0) return false;
        bool const video = IsVideo(m_current);
        if (first && plan.second && !GridFor(plan.input, plan.scale, TilingFor(plan.input, plan.scale, video), *first)) return false;
        if (plan.shrink)
        {
            if (first && !plan.second && !GridFor(plan.input, plan.scale, TilingFor(plan.input, plan.scale, video), *first)) return false;
            return FinerGrid(plan, grid);
        }
        PixelSize const input = plan.second ? Upscaled(plan.input, 4) : plan.input;
        int32_t const scale = plan.second ? plan.second : plan.scale;
        return GridFor(input, scale, TilingFor(input, scale, video), grid);
    }

    // "1152 x 768, faithful" or "832 x 1024 at tier 768, cheap": the tier is named when it is not the one set.
    std::wstring MainWindow::AutoDetail(InputPlan const& plan)
    {
        Placement const& p = plan.placement;
        std::wstring const size = std::to_wstring(p.bucket.w) + L" x " + std::to_wstring(p.bucket.h);
        std::wstring const recipe = std::wstring(Str(plan.choice.recipe == Recipe::Cheap ? L"RecipeCheap"
                                                     : plan.choice.recipe == Recipe::X4  ? L"RecipeX4"
                                                                                         : L"RecipeFaithful"));
        if (p.tier != Ctx().settings.options.buckets.resolution)
            return std::wstring(StrF(L"AutoDetailTier", {size, std::to_wstring(p.tier), recipe}));
        return std::wstring(StrF(L"AutoDetail", {size, recipe}));
    }

    // One line in the report of the copy the picture belongs to (Report.h): only in Auto with a copy of the folder
    // tree, for the pictures of a run.
    void MainWindow::AppendReport(uint64_t id, char const* status, std::wstring const& note)
    {
        auto const& s = Ctx().settings;
        // As it was begun: its state is another by now, so that Simple would say how the next one will be.
        auto const work = m_work.find(id);
        bool const begun = !WithOptions::Active() && std::string_view(status) != "skipped" && work != m_work.end() && work->second.begunSimple;
        RemoteSetup const* const shared = SplitSetup(id, true);
        UpscaleOptions const o = shared ? SplitOptions(id, *shared) : begun ? *work->second.begunSimple ? SimpleOptions(s.options) : s.options : InEffect();
        if (o.resize.mode != ResizeMode::Auto || s.outputLocation != OutputLocation::TreeCopy || !s.saveAutomatically) return;
        QueueItem const* item = m_queue.Find(id);
        if (!item || item->pasted || item->viewOnly) return;
        std::wstring const copyRoot = TreeCopyRootFor(SourceRootOf(*item), s);
        if (copyRoot.empty()) return;
        ReportFacts f;
        std::wstring const name = std::filesystem::path(item->path).filename().wstring();
        f.source = ToUtf8(item->relativeDir.empty() ? name : item->relativeDir + L"\\" + name);
        if (std::string_view(status) == "saved" && item->outputPath.size() > copyRoot.size() + 1 &&
            _wcsnicmp(item->outputPath.c_str(), copyRoot.c_str(), copyRoot.size()) == 0)
            f.result = ToUtf8(item->outputPath.substr(copyRoot.size() + 1));
        f.status = status;
        f.note = ToUtf8(note);
        f.settings = o.buckets;
        if (auto it = m_work.find(id); it != m_work.end() && it->second.automatic)
        {
            ItemWork const& w = it->second;
            f.sourceSize = w.sourceSize;
            f.plan = w.plan;
            f.tiles = w.job ? w.job->Grid().tile_count : 0;
            f.bwMeasured = true;
            f.bwResidue = w.bw.residue;
            f.blackAndWhite = w.bw.blackAndWhite;
            f.measures = w.measures;
            ColorEstimate const* color = SelectedColor(w);
            if (o.colorRestore != ColorRestoreMode::Never && color)
            {
                f.colorMeasured = true;
                f.colorWeight = ColorWeight(o.colorRestore, *color);
                f.colorChange = color->transform.change;
            }
            else if (RestorePass(id))
            {
                f.colorMeasured = true;
                f.colorWeight = RestoredWeight(o, it->second, false);
            }
            else if (Painted(w))
            {
                f.colorMeasured = true;
                f.colorWeight = 1;
            }
            else if (o.colorRestore != ColorRestoreMode::Never && SelectedColorKind() != ColorKind::Restorer && SelectedColorKind() != ColorKind::Painter && ColorReady(id, w)) // a colorizer: no change measured
            {
                f.colorMeasured = true;
                Adapters::Entry const* const adapter = AdapterFor(id);
                f.colorWeight = adapter ? AdapterWeight(OptionsFor(id), *adapter, it->second) : ColorizeWeight(o.colorRestore, w.bwResidue);
            }
            if (f.note.empty() && f.status == "saved") f.note = w.plan.choice.reasons; // why this recipe
        }
        std::wstring const report = copyRoot + L"\\" + kReportFileName;
        // The copy's top folder may not exist yet (a skipped first picture).
        // A picture skipped as too small is skipped again on every resume: listed once.
        if (f.status == "skipped")
        {
            auto known = m_reportSkipped.find(report);
            if (known == m_reportSkipped.end()) known = m_reportSkipped.emplace(report, ReportSourcesWith(report, "skipped")).first;
            if (!known->second.insert(f.source).second) return;
        }
        std::error_code ec;
        std::filesystem::create_directories(copyRoot, ec);
        if (!AppendReportRow(report, MakeReportRow(f)) && m_reportsFailed.insert(report).second)
            ShowMessage(StrF(L"MsgReportFailed", {report}), InfoBarSeverity::Warning);
    }

    // ---- progress ----------------------------------------------------------------------------------------------

    std::wstring MainWindow::SecondsPerTileKey(int32_t scale) const
    {
        ModelFile const* m = SelectedModel();
        std::wstring fp = m ? std::wstring(to_hstring(m->info.fingerprint)) : L"none";
        std::wstring key = fp + L"|x" + std::to_wstring(scale);
        if (ActiveVae().info.vae_layout == SRUP_VAE_TAEF1) key += L"|taef1"; // a faster VAE: tiles of their own speed
        // The speed depends on the cards: the cards the model is loaded on (before a load, the chosen ones) are part of
        // the key, in a fixed order. Card 0 alone keeps the key it always had, so a measured time stays.
        std::vector<int32_t> const devices = m_loadedDevices.empty() ? ChosenGpus().devices : m_loadedDevices;
        if (devices.size() == 1 && devices[0] == 0) return key;
        std::vector<std::string> ids;
        for (int32_t device : devices)
            for (auto const& g : m_gpus)
                if (g.index == device) ids.push_back(g.uuid.substr(0, 8));
        std::sort(ids.begin(), ids.end());
        for (auto const& id : ids) key += L"|g" + FromUtf8(id);
        return key;
    }

    double MainWindow::SecondsPerTile(int32_t scale) const
    {
        auto const& map = Ctx().settings.secondsPerTile;
        auto it = map.find(SecondsPerTileKey(scale));
        return it == map.end() ? 0.0 : it->second;
    }

    int32_t MainWindow::JobScale(uint64_t id) const
    {
        auto it = m_work.find(id);
        if (it != m_work.end() && it->second.job) return it->second.job->Grid().scale;
        return Twice(id) ? 4 : InEffect(id).scale;
    }

    std::wstring MainWindow::DurationText(double seconds) { return Duration(seconds); }

    double MainWindow::TileCost(srup_grid const& g) { return TileAreaFactor(g); }

    double MainWindow::SecondsPerWrite() const { return m_writesMeasured > 0 ? m_writeSeconds / m_writesMeasured : 0.0; }

    // The bar, and the same on the taskbar button; activity while there is nothing to count yet.
    void MainWindow::ShowProgress(int64_t done, int64_t total, bool counted)
    {
        RunProgress().IsIndeterminate(!counted);
        if (counted) RunProgress().Value(double(done) / double(total));
        auto tb = Taskbar();
        if (!tb) return;
        tb->SetProgressState(m_hwnd, counted ? TBPF_NORMAL : TBPF_INDETERMINATE);
        if (counted) tb->SetProgressValue(m_hwnd, ULONGLONG(done), ULONGLONG(total));
    }

    void MainWindow::ClearProgress()
    {
        RunProgress().IsIndeterminate(false);
        RunProgress().Value(0);
        if (auto tb = Taskbar()) tb->SetProgressState(m_hwnd, TBPF_NOPROGRESS);
    }

    // "name: tile 3 of 20, about 4 s left"; of a single tile or one pass "name: upscaling, about 1 s left". `left` may be empty.
    hstring MainWindow::TilesText(std::wstring const& name, int32_t done, int32_t tiles, std::wstring const& left) const
    {
        if (tiles == 1) return left.empty() ? StrF(L"RunStatusUpscaling", {name}) : StrF(L"RunStatusUpscalingLeft", {name, left});
        std::wstring const n = std::to_wstring(done), m = std::to_wstring(tiles);
        return left.empty() ? StrF(L"RunStatusTile", {name, n, m}) : StrF(L"RunStatusTileLeft", {name, n, m, left});
    }

    // One bar for the whole queue, counted in tiles and one step per file for its end, so that it is full only when
    // every result is written; with the time left from the measured seconds per tile and write. The same on the
    // taskbar button (UI design 3.4). While the sizes are still being read it shows activity instead of a value.
    void MainWindow::UpdateRunProgress()
    {
        if (!m_running) return;
        if (m_split) return UpdateSplitStatus();
        ProgressCount const p = CountProgress(RunFiles(), m_runSizesPending);
        // One tile, or the whole picture in one pass: nothing to count until it is there.
        QueueItem const* running = m_queue.Find(m_runItem);
        bool const counted = p.known && !(m_runIds.size() == 1 && running && running->state == ItemState::Running && running->tileCount == 1 && running->tileDone == 0);
        ShowProgress(p.done, p.total, counted);
        if (std::wstring const line = RunLine(p, kStatusName, true); !line.empty()) RunStatusText().Text(line);
    }

    std::vector<ProgressFile> MainWindow::RunFiles()
    {
        std::vector<ProgressFile> files;
        files.reserve(m_runIds.size());
        for (uint64_t id : m_runIds)
        {
            QueueItem const* item = m_queue.Find(id);
            if (!item) continue;
            ProgressFile f;
            f.tiles = item->tileCount;
            f.tilesDone = item->tileDone;
            f.writes = Ctx().settings.saveAutomatically;
            // A colour adapter's steps count as tiles: each takes about as long.
            if (int32_t const steps = f.tiles > 0 ? ColorSteps(id) : 0; steps > 0)
            {
                f.tiles += steps;
                f.tilesDone += ColorStepsDone(id, steps);
            }
            // So do the places that are redrawn, once they are known.
            if (auto w = m_work.find(id); f.tiles > 0 && w != m_work.end() && w->second.redrawn)
            {
                f.tiles += int64_t(w->second.redrawn->Pieces().size());
                f.tilesDone += int64_t(w->second.redrawn->Done());
            }
            // And the tiles at 2x for the soft parts: those that are there, and with a request under way those it still makes.
            if (auto w = m_work.find(id); f.tiles > 0 && w != m_work.end() && w->second.soft)
            {
                int64_t const there = int64_t(w->second.soft->tiles.size());
                bool const more = m_redrawRun && m_redrawRun->kind == RedrawKind::Soft && m_redrawRun->item == id;
                f.tiles += there + (more ? int64_t(m_redrawRun->total - m_redrawRun->Done()) : 0);
                f.tilesDone += there;
            }
            if (auto w = m_work.find(id); w != m_work.end() && w->second.job) f.tileWeight = TileAreaFactor(w->second.job->Grid());
            switch (item->state)
            {
            case ItemState::Saving: f.stage = ProgressFile::Stage::Writing; break;
            case ItemState::Saved:
            case ItemState::Finished:
            case ItemState::Failed:
            case ItemState::Skipped: f.stage = ProgressFile::Stage::Done; break;
            default: f.stage = ProgressFile::Stage::Upscaling; break;
            }
            if (HeldPaid(id)) // an earlier result, there until the model is loaded
            {
                f.stage = ProgressFile::Stage::Upscaling;
                f.tilesDone = 0;
            }
            files.push_back(f);
        }
        return files;
    }

    // The status line of a run here: the file under way and how far it is. `nameLength`: what is left of a long name.
    std::wstring MainWindow::RunLine(ProgressCount const& p, size_t nameLength, bool withTime)
    {
        QueueItem const* const running = m_queue.Find(m_runItem);
        if (!running || running->state != ItemState::Running)
        {
            // Or a file whose passes before the last one are under way.
            for (uint64_t id : m_runIds)
            {
                auto const w = m_work.find(id);
                QueueItem const* const item = m_queue.Find(id);
                if (w == m_work.end() || !w->second.earlier || w->second.earlier->pass == 0 || !item || item->state != ItemState::Decoding) continue;
                double const spt = SecondsPerTile(JobScale(id));
                std::wstring const name = ShortenMiddle(FileNameOf(item->path), nameLength), pass = std::to_wstring(w->second.earlier->pass),
                                   passes = std::to_wstring(w->second.earlier->passes);
                return std::wstring(withTime && spt > 0 && p.tilesLeft > 0 ? StrF(L"RunStatusPassLeft", {name, pass, passes, Duration(SecondsLeft(p, spt, SecondsPerWrite()))})
                                                                           : StrF(L"RunStatusPass", {name, pass, passes}));
            }
            QueueItem const* const saving = m_runWrites.empty() ? nullptr : m_queue.Find(*m_runWrites.begin());
            return saving ? std::wstring(StrF(L"RunStatusSaving", {ShortenMiddle(FileNameOf(saving->path), nameLength)})) : std::wstring();
        }
        double const spt = SecondsPerJobTile(m_runItem);
        std::wstring const name = ShortenMiddle(FileNameOf(running->path), nameLength);
        std::wstring left = withTime && spt > 0 && p.tilesLeft > 0 ? Duration(SecondsLeft(p, spt, SecondsPerWrite())) : std::wstring();
        if (withTime && m_ultraRun == m_runItem) // its passes have tiles of their own speeds
            if (auto const w = m_work.find(m_runItem); w != m_work.end() && w->second.job)
                if (double const s = SecondsToCome(w->second); s > 0) left = Duration(s + SecondsPerWrite());
        ColorRun const* coloring = ColoringOf(m_runItem);
        if (!coloring && (running->tileDone == 0 || running->tileDone == running->tileCount)) coloring = PassOf(m_runItem); // else its tiles are under way
        std::wstring const redrawing = !coloring && (m_redrawRun || running->tileDone == running->tileCount) ? RedrawText(m_runItem, name) : std::wstring();
        return coloring            ? std::wstring(ColoringText(*coloring, name, left))
               : redrawing.empty() ? std::wstring(TilesText(name, running->tileDone, running->tileCount, left))
                                   : redrawing;
    }

    // The preview's progress, where a run's is and as a run has it: the tiles in view, and of 16x the first pass before them. Not of
    // a video's still: the line has the video's own state.
    bool MainWindow::UpdatePreviewProgress()
    {
        QueueItem const* item = m_queue.Find(m_current);
        auto const it = m_work.find(m_current);
        if (!item || item->kind != ItemKind::Picture || it == m_work.end() || !it->second.job || it->second.key != JobKey() || !PreviewUnderWay()) return false;
        ItemWork const& w = it->second;
        int32_t done = 0;
        int32_t const inView = TilesUnderView(nullptr, &done);
        ProgressFile f = PreviewProgress(w.first ? w.first->Grid().tile_count : 0, w.first ? w.first->TilesDone() : 0, inView, done, m_previewLeftOut);
        if (f.tiles <= 0) return false;
        // After a stroke most tiles are there already: "2 of 6 tiles changed".
        bool const changed = m_touchLineChanged > 0 && m_touchLineChanged < inView && m_touchLineView == PreviewView();
        if (changed)
        {
            f.tiles = m_touchLineChanged;
            f.tilesDone = std::max(0, done - (inView - m_touchLineChanged));
        }
        f.tileWeight = TileAreaFactor(w.job->Grid());
        ProgressCount const p = CountProgress({f}, false);
        ShowProgress(p.done, p.total, f.tiles > 1 || f.tilesDone > 0);
        if (changed)
        {
            RunStatusText().Text(StrF(L"PreviewTilesChanged", {std::to_wstring(m_touchLineChanged), std::to_wstring(inView)}));
            return true;
        }
        double const spt = SecondsPerJobTile(m_current);
        RunStatusText().Text(TilesText(ShortenMiddle(FileNameOf(item->path), kStatusName), int32_t(f.tilesDone), int32_t(f.tiles),
                                       spt > 0 && p.tilesLeft > 0 ? Duration(SecondsLeft(p, spt, 0)) : std::wstring()));
        return true;
    }

    // Before a run, what it will cost for the file shown: "16 tiles, about 6 s" (UI design 3.4); while its preview is under way, that.
    void MainWindow::UpdateRunEstimate()
    {
        // (A frame after the last tile: the viewer uses the time from now on.)
        if (std::exchange(m_wasUnderWay, PreviewUnderWay()) && !m_wasUnderWay) AskFrame();
        if (m_closing || m_running || OtherRun() || m_remoteStatusShown || !m_colorings.empty()) return; // the line shows their progress
        if (RedrawProgress() || UpdatePreviewProgress()) return;
        ClearProgress();
        if (!m_runNote.empty() && m_runNoteKey == std::to_wstring(m_current) + L"|" + JobKey())
        {
            RunStatusText().Text(m_runNote); // the preview that goes on after the run does not replace it
            return;
        }
        m_runNote.clear();
        // A note from the last scan (tree copies left out) comes first.
        auto show = [this](std::wstring const& text) {
            RunStatusText().Text(m_scanNote.empty() ? text : text.empty() ? m_scanNote : m_scanNote + L" " + text);
        };
        if (CurrentViewOnly())
        {
            show(L""); // a result shown on its own is not upscaled
            return;
        }
        if (QueueItem const* item = m_queue.Find(m_current); item && item->kind == ItemKind::Video)
        {
            show(std::wstring(VideoStateText(*item))); // its size and the time expected, as on its row
            return;
        }
        auto known = m_sizeById.find(m_current);
        if (known == m_sizeById.end() || known->second.w == 0)
        {
            show(L"");
            return;
        }
        auto const& s = Ctx().settings;
        srup_grid grid{}, first{};
        grid.size = sizeof(grid);
        if (!CurrentGrid(grid, &first) || grid.tile_count <= 0)
        {
            auto it = m_work.find(m_current);
            // Auto: a picture too small for the minimum tier says so instead of an estimate.
            show(it != m_work.end() && it->second.skipped && it->second.key == JobKey() ? it->second.error : std::wstring());
            return;
        }
        // The job of another touch-up is made in a fraction of a second, and then it is known what it still needs: the line waits for that.
        if (auto it = m_work.find(m_current); it != m_work.end() && ((it->second.healing && it->second.touched && TilesHeld(it->second) > 0) || (it->second.before && it->second.second))) return;
        int32_t tiles = grid.tile_count + first.tile_count;
        if (auto it = m_work.find(m_current); it == m_work.end() || !it->second.job || it->second.key != JobKey()) tiles += EarlierTiles(known->second, StillOptions(m_current));
        int32_t left = tiles;
        if (auto it = m_work.find(m_current); it != m_work.end() && it->second.job && it->second.key == JobKey())
        {
            tiles = TileCount(it->second);
            left = tiles - TilesHeld(it->second);
        }
        // A colour adapter's steps, each about as long as a tile.
        if (int32_t const steps = ColorSteps(m_current, first.tile_count ? &first : &grid); steps > 0) left += steps - ColorStepsDone(m_current, steps);
        double const spt = s.remote.upscaleOn == UpscaleOn::RentedGpu ? 0.0 : SecondsPerTile(grid, first); // the time is this PC's
        // Saved automatically: the write after the last tile is part of the wait.
        double const write = s.saveAutomatically && m_queue.Find(m_current) ? SecondsPerWrite() : 0.0;
        std::wstring const count = tiles == 1 && grid.tiling == SRUP_TILING_WHOLE ? std::wstring(Str(L"TileCountOnePass"))
                                   : tiles == 1 ? std::wstring(Str(L"TileCountOne")) : std::wstring(StrF(L"TileCount", {std::to_wstring(tiles)}));
        std::wstring text = left <= 0 ? std::wstring(StrF(L"RunEstimateDone", {count}))
                            : spt > 0 ? std::wstring(StrF(L"RunEstimate", {count, Duration(spt * left * TileAreaFactor(grid) + write)}))
                                      : count;
        if (auto it = m_work.find(m_current); left <= 0 && it != m_work.end())
            for (std::wstring const& note : {RedEyeNote(it->second), RedrawNote(m_current, it->second)})
                if (!note.empty()) text += (text.ends_with(L'.') ? L" " : L". ") + note;
        // The file's tile cache against the RAM available (advisory, UI design 9 and 10).
        srup_memory_estimate estimate;
        if (left > 0 && SelectedModel() && !m_catalog.vae.path.empty() &&
            EstimateMemory(Ctx().engine, SelectedModel()->info, ActiveVae().info, s.int8Fused ? SRUP_INT8_DEFAULT : SRUP_INT8_DEQUANT, JobAttention(), &grid,
                           estimate))
        {
            uint64_t const available = AvailableHostMemory();
            if (available && estimate.host_job > available) text += L" " + std::wstring(StrF(L"HostMemoryWarning", {FormatBytes(estimate.host_job), FormatBytes(available)}));
        }
        show(text);
    }

    void MainWindow::UpdateUpscaleUi()
    {
        bool const waited = ColoringWaited();
        hstring const label = m_remoteRunning                          ? Str(m_remoteStopping ? L"RemoteStopNowButton" : L"RemoteStopButton")
                              : m_running || (waited && !OtherRun())   ? Str(L"CancelButtonText")
                              : m_videoRunning                         ? Str(L"VideoStopButtonText")
                                                                       : Str(L"UpscaleButtonText/Text");
        UpscaleButtonText().Text(label);
        hstring const tip = Str(m_remoteRunning                        ? (m_remoteStopping ? L"RemoteStopNowTip" : m_split ? L"SplitStopTip" : L"RemoteStopTip")
                                : m_running || (waited && !OtherRun()) ? L"CancelTip"
                                : m_videoRunning                       ? L"VideoStopTip"
                                                                       : L"UpscaleTip");
        if (unbox_value_or<hstring>(ToolTipService::GetToolTip(UpscaleButton()), L"") != tip) ToolTipService::SetToolTip(UpscaleButton(), box_value(tip));
        Automation::AutomationProperties::SetName(UpscaleButton(), label);
        bool const anyToRun = std::any_of(m_queue.Items().begin(), m_queue.Items().end(), [](QueueItem const& q) { return !q.viewOnly && q.kind == ItemKind::Picture; });
        UpscaleButton().IsEnabled(m_running || OtherRun() || waited || (m_engine && anyToRun) || AnyVideoToRun());
        SaveAsButton().IsEnabled(CanSaveCurrent());
        UpdateUltraUi();
        UpdateSmallFacesUi();
        UpdateTouchUi();
        UpdateEjectUi();
        UpscaleOnCombo().IsEnabled(!m_running && !OtherRun() && !m_remoteAsking);
    }

    void MainWindow::RefreshRow(uint64_t id)
    {
        QueueItem* item = m_queue.Find(id);
        if (!item) return;
        if (auto row = m_rowById.find(id); row != m_rowById.end())
        {
            row->second.StateText(StateText(*item));
            row->second.Resumable(item->kind == ItemKind::Video && item->state == ItemState::Paused);
        }
        UpdateQueueSummary();
    }

    ITaskbarList3* MainWindow::Taskbar()
    {
        if (!m_taskbar)
        {
            if (FAILED(CoCreateInstance(CLSID_TaskbarList, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(m_taskbar.put())))) return nullptr;
            if (FAILED(m_taskbar->HrInit())) m_taskbar = nullptr;
        }
        return m_taskbar.get();
    }

    // ---- the result --------------------------------------------------------------------------------------------

    // The result, composed with the operations, written in the format set in Settings (a PNG with its record) with the
    // source's metadata on a worker thread (UI design 6).
    // For a result from a rented GPU the settings are swapped meanwhile (WithOptions): this and WriteResult read what they need
    // and return; they must not wait, nor open a window.
    bool MainWindow::SaveResult(uint64_t id)
    {
        QueueItem* item = m_queue.Find(id);
        if (!item) return false;
        ItemWork& w = m_work[id];
        bool const ultra = m_ultraRun == id;
        if (ultra)
        {
            m_ultraMade = true;
            m_ultraDone[id].insert(w.key); // it is shown from now on, for these settings
        }
        size_t const names = m_reserved.size();
        ItemState const before = item->state;
        std::wstring path = Ctx().settings.saveAutomatically ? ResultPathFor(*item, m_reserved, ultra) : std::wstring();
        if (path.empty() && ultra) // as below
        {
            m_ultraUnsaved[id] = w.key;
            ShowMessage(Str(L"QueueStateFinished"), InfoBarSeverity::Informational);
            return false;
        }
        if (path.empty()) // not saved automatically, or a pasted picture and Windows names no folder for it: it waits for Save as
        {
            item->state = ItemState::Finished;
            item->resultKey = w.key;
            TouchResult& result = m_touchResults[id];
            result.known = true;
            result.last = w.touch;
            RefreshRow(id);
            ShowAsNow(id);
            UpdateRunProgress();
            UpdateUpscaleUi();
            return false;
        }
        uint64_t const write = m_writeCounter + 1; // WriteResult's
        try
        {
            // In the copy of the folder tree a photo is upscaled again only for another touch-up. The result there stays, and the names of the others are theirs.
            if (Ctx().settings.outputLocation == OutputLocation::TreeCopy && !item->pasted && (ultra || FileExists(path)))
                path = FreeResultName(path, [&](std::wstring const& name) {
                    return FileExists(name) || StemInFolderOf(item->path, name) || std::any_of(m_queue.Items().begin(), m_queue.Items().end(), [&](QueueItem const& other) {
                               return other.kind == ItemKind::Picture && !other.viewOnly && !other.pasted && SamePath(TreeCopyTarget(other, Ctx().settings), name);
                           });
                }, m_reserved);
            item->state = ItemState::Saving;
            if (m_running && id != m_remoteWriting) m_runWrites.insert(id); // a kept remote result is not this run's
            m_writeStarted[id] = std::chrono::steady_clock::now();
            RefreshRow(id);
            UpdateRunProgress();
            if (ultra) m_ultraWrites.insert(write);
            WriteResult(id, path, Ctx().settings.outputFormat, false);
        }
        catch (...)
        {
            item->state = before;
            m_runWrites.erase(id);
            m_ultraWrites.erase(write);
            m_writeStarted.erase(id);
            if (ultra) m_ultraUnsaved[id] = w.key; // asked about before it is lost
            if (m_reserved.size() > names) std::erase_if(m_reserved, [&](std::wstring const& name) { return SamePath(name, path); });
            throw;
        }
        return true;
    }

    // Without the memory for the words: only the status.
    EngineError MainWindow::CaughtError() noexcept
    {
        EngineError e;
        e.status = SRUP_E_INTERNAL;
        try
        {
            try
            {
                throw;
            }
            catch (std::bad_alloc const&)
            {
                e.status = SRUP_E_HOST_OUT_OF_MEMORY;
                e.message = ToUtf8(Str(L"ErrorNoHostMemory"));
            }
            catch (std::exception const& ex)
            {
                e.message = ex.what();
            }
            catch (hresult_error const& ex)
            {
                e.message = ToUtf8(ex.message());
            }
        }
        catch (...)
        {
        }
        return e;
    }

    void TellWindow(Microsoft::UI::Dispatching::DispatcherQueue const& window, Microsoft::UI::Dispatching::DispatcherQueueHandler const& f) noexcept
    {
        for (;;)
        {
            try
            {
                window.TryEnqueue(f); // false: the window is closed
                return;
            }
            catch (...)
            {
                Sleep(200);
            }
        }
    }

    void MainWindow::WriteResult(uint64_t id, std::wstring const& path, OutputFormat format, bool saveAs)
    {
        QueueItem* item = m_queue.Find(id);
        ItemWork& w = m_work[id];
        if (!item || !w.job) return;
        // A paid result is written without what Advanced had for it: known now, for the button can be switched while it is written.
        bool const whole = Ctx().settings.advanced || !Switched(id);
        if (saveAs && whole) TakeColorChoice(id); // of a rented GPU's result
        struct Pending
        {
            std::map<uint64_t, std::function<void()>>& writes;
            std::unordered_map<uint64_t, TouchWritten>& touches;
            decltype(m_outputWriting)& outputs;
            uint64_t const id;
            bool handedOver = false; // OnResultWritten comes, and takes it out of all
            Pending(std::map<uint64_t, std::function<void()>>& all, std::unordered_map<uint64_t, TouchWritten>& allTouches, decltype(m_outputWriting)& allOutputs, uint64_t number)
                : writes(all), touches(allTouches), outputs(allOutputs), id(number)
            {
                all.try_emplace(number);
            }
            ~Pending()
            {
                if (handedOver) return;
                writes.erase(id);
                touches.erase(id);
                outputs.erase(id);
            }
        } pending(m_writesPending, m_touchWriting, m_outputWriting, ++m_writeCounter);
        // How it ends, and the window's part of that: made here, for afterwards there may be no memory left.
        struct Written
        {
            EngineError e;
            SidecarCopy copied;
            bool skinFailed = false; // the result is written without it
            bool noThread = false;   // it has not begun
            uint64_t drawnFor = 0;   // the job whose redrawn layer it has (WriteWithoutSoft)
            std::atomic<bool> done = false; // the rest is there to be read
        };
        auto const written = std::make_shared<Written>();
        if (!saveAs && id != m_remoteWriting && !m_ultraWrites.count(pending.id)) // its line of the report, which a resumed run does not add
            m_writesPending[pending.id] = [this, written, id, path] {
                QueueItem* const row = m_queue.Find(id);
                if (!row || !written->done || !written->e.Ok()) return;
                row->outputPath = path;
                AppendReport(id, "saved", {});
            };
        Microsoft::UI::Dispatching::DispatcherQueueHandler const over = [weak = get_weak(), written, id, pendingId = pending.id, path, key = w.key, format, saveAs, whole] {
            auto self = weak.get();
            if (!self) return;
            if (auto it = self->m_work.find(id); it != self->m_work.end()) it->second.skinFailed = written->skinFailed;
            if (written->e.soft && self->WriteWithoutSoft(id, pendingId, path, key, format, saveAs, written->drawnFor)) return;
            self->OnResultWritten(id, pendingId, path, key, written->e, saveAs, whole, written->copied);
        };
        Adapters::Entry const* const adapter = AdapterFor(id);
        bool const uncoloured = w.greyed && !(adapter && w.chroma.count(ColorKey(id, adapter->info.id))); // of a photo in colour
        bool const lacks = RedrawLacks(id, false); // (no search for faces begins here: whoever saves has seen to that)
        if (NeedsPass(id) || uncoloured || JobWaits(w) || lacks || w.job->IsPlanned())
        {
            // Never a result without what was asked for: whoever saves has seen to it (OnRunDone, WithColors).
            written->e.status = SRUP_E_INTERNAL;
            written->e.message = lacks                ? "a place of this picture has not been redrawn"
                                 : w.job->IsPlanned() ? "the second pass has not been made"
                                                      : "the adapter has not run on this picture";
            DispatcherQueue().TryEnqueue(over);
            pending.handedOver = true;
            return;
        }
        // The folder of a mirrored subfolder may not exist yet.
        if (size_t slash = path.find_last_of(L"\\/"); slash != std::wstring::npos)
        {
            std::wstring const dir = path.substr(0, slash);
            SHCreateDirectoryExW(nullptr, dir.c_str(), nullptr);
            // SHCreateDirectoryExW stops at MAX_PATH; a deeper folder (copy of a folder tree) is made level by level.
            if (GetFileAttributesW(dir.c_str()) == INVALID_FILE_ATTRIBUTES)
            {
                std::error_code ec;
                std::filesystem::create_directories(dir, ec);
            }
        }
        // The operations as they are set now, the pre-resize as the job was made: it can have been changed while the
        // tiles were computed.
        UpscaleOptions o = item->kind == ItemKind::Picture ? OptionsFor(id) : InEffect(id);
        o.resize = w.options.resize;
        o.buckets = w.options.buckets;
        o.passes = w.options.passes;
        o.passesResize = w.options.passesResize;
        o.twice = w.options.twice;
        bool const guided = GuidedIn(o) != nullptr;
        if (guided || Painted(w)) o.keepTint = 0; // not for these
        PostOptions post = PostFor(id, true);
        if (post.redrawn) written->drawnFor = post.redrawn->JobId();
        EngineApi const& api = Ctx().engine;
        PixelSize const sourceSize{uint32_t(api.srup_image_width(w.source.get())), uint32_t(api.srup_image_height(w.source.get()))};
        PixelSize const inputSize = EarlierPasses(o) > 0 ? PreResize(sourceSize, o.resize)
                                                         : PixelSize{uint32_t(FirstJob(w)->Grid().width), uint32_t(FirstJob(w)->Grid().height)};
        o.creativity = w.options.creativity;
        // Auto (training buckets): the model's output is resampled to the bucket, exactly, before anything else is done
        // with it; the black-and-white measurement was made when the picture was prepared.
        bool const automatic = w.automatic && o.resize.mode == ResizeMode::Auto;
        PixelSize const bucket = automatic ? w.plan.result : PixelSize{};
        // Output size: the last step, after Sharpen.
        PixelSize const back = o.output.mode == OutputMode::Original ? OriginalSize(sourceSize, o.resize) : PixelSize{};
        PixelSize const saved = SavedSize(w, o.output);
        if (automatic) o.output.mode = OutputMode::Upscaled; // the bucket
        srup_grid const& made = w.job->Grid();
        std::string const sizeJson = OutputSizeJson(o.output, saved.w ? saved : PixelSize{uint32_t(made.output_width), uint32_t(made.output_height)});
        int8_t knownBw = automatic ? int8_t(w.bw.blackAndWhite ? 1 : 0) : int8_t(-1);
        // The colour model's id, the first one's for an empty setting; a colorizer's or an adapter's, and one that is not
        // installed, as set.
        ColorModels::Entry const* colorModel = ColorKindOf(o.colorModel) == ColorKind::Model ? m_colorModels->Find(o.colorModel) : nullptr;
        std::string const colorizer = SelectedColorizer();
        w.colorizeFailed = !colorizer.empty() && ColorizeDevice() >= 0 && !ColorReady(id, w) &&
                           (w.bwResidue < 0 ? o.colorRestore != ColorRestoreMode::Never : ColorizeWeight(o.colorRestore, w.bwResidue) > 0);
        std::string const colorJson = ColorRecordJson(o.colorRestore, colorModel ? colorModel->id : o.colorModel,
                                                      Painted(w) ? 1.0 : post.color.Colors() ? post.color.weight : 0.0, o.keepTint, post.color.restored.get(),
                                                      w.toned != nullptr);
        // A colorizer's part as the command line writes it (its "strength": the share of the new colours).
        bool const colorized = post.color.Colors() && post.color.colorize;
        bool const redrawn = Painted(w) && RedrawsPhoto(w.painted->info), neutral = redrawn && MakesBlackAndWhite(w.painted->info);
        // With Saturation at -100 the photo went in without any color, whatever the file has.
        bool const unsaturated = w.touch && w.touch->touch.tones.saturation == -100 && w.touchPicture && !w.touchPicture->color && !post.color.Colors();
        if (neutral || unsaturated) knownBw = 1;
        bool const recolored = Painted(w) && !redrawn && !PaintSeesGrey(w, w.painted->info); // painted from the photo's own colours
        std::string const colorizeJson = colorized
                                             ? ColorizeRecordJson(o.colorModel, post.color.weight * (1.0 - std::clamp(o.keepTint, 0.0, 1.0)),
                                                                  *post.color.chroma, w.toned != nullptr, SRUP_COLORIZE_TONE, guided ? &o.contrast : nullptr)
                                         : Painted(w) ? PaintRecordJson(*w.painted, neutral ? 0.0 : recolored || redrawn ? o.recolorStrength / 100.0 : 1.0,
                                                                        recolored || redrawn ? &o.contrast : nullptr, w.toned != nullptr, w.options.colorInput, neutral ? o.filmGrain : 0)
                                                      : std::string();
        std::string const toneJson = w.toned ? ToneRecordJson(*w.toned, w.options.toneHighlights, w.options.toneShadows) : std::string(); // the job's
        // The faces whose drawings the picture has, and how many of those are laid back.
        std::shared_ptr<RedrawLayer const> const lies = w.first ? w.secondOf : w.redrawn;
        std::optional<SmallFaces> const facesDrawn = lies ? lies->FacesDrawn() : std::nullopt;
        auto const facesFound = SmallFacesOf(id, false);
        SmallFaces const* const smallFaces = facesDrawn ? &*facesDrawn : facesFound && facesFound->heads.empty() ? facesFound.get() : nullptr;
        Adapters::Entry const* const lines = LinesBy(id);
        std::string const options = OptionsJson(o, inputSize, automatic ? &w.plan : nullptr, toneJson, colorJson, colorizeJson, back, w.sized.Active() || IsUltra(w) ? nullptr : w.first.get(), w.options.evenBlur, sizeJson,
                                                w.touch ? TouchRecordJson(w.touch->touch, sourceSize, !w.touch->wishes ? std::string() : lines ? std::string(lines->info.id) : w.strokesId) : std::string(),
                                                IsUltra(w) ? std::string() : SmallFacesEntry(o.smallFaces && !w.rented && item->kind == ItemKind::Picture && SmallFacesHere(id), smallFaces, lies ? lies->FacesRebuilt() : 0, lies ? lies->SoftHeads() : nullptr),
                                                w.redEyes >= 0 ? RedEyeJson(size_t(w.redEyes)) : std::string(),
                                                TrueSizeRecord(id, w, o.output) + (IsUltra(w) ? (w.sized.Active() ? ", " : "") + UltraRecord(w) : std::string()));
        // Its other metadata says what AI did to it: soft parts are nothing that was drawn. Strokes: only those that are in the picture (TouchedPicture). A photo that no look colors is
        // black-and-white when it has no color of its own.
        AiParts ai;
        ai.faces = lies ? lies->FacesRebuilt() : 0;
        ai.places = lies ? lies->PlacesDrawn() : 0;
        ai.drawnAnew = redrawn;
        ai.strokes = w.touchPicture && w.touchPicture->hints && !w.touchPicture->hints->Blocks().empty(); // (those that a look colored are not hints)
        ai.onGrey = ai.strokes && (Painted(w) ? ColoredFromGrey(w, w.painted->info) : PaintedFromGrey(w)); // (which may have to measure the photo)
        srup_ai_use const aiUse = AiUseOf(ai);
        std::string const name = ToUtf8(FileNameOf(item->path));
        int32_t const jpegQuality = Ctx().settings.jpegQuality;
        bool const greyAsGrey = Ctx().settings.saveGreyAsGreyscale && !(colorized && o.keepTint < 1) && (!Painted(w) || neutral) && // colours asked for are kept
                                !(w.touchPicture && w.touchPicture->color);
        // Copy of the folder tree: the source's sidecars go beside its result once it is written (not with Save as).
        std::vector<std::wstring> sidecars;
        if (!saveAs && Ctx().settings.outputLocation == OutputLocation::TreeCopy && !item->pasted)
        {
            if (!m_treeSources) m_treeSources = std::make_unique<FolderFiles>(m_extensions);
            sidecars = m_treeSources->SidecarsOf(item->path);
        }
        Engine::Fields const answer = StrokeAnswer(id, w.touch);
        m_outputWriting[pending.id] = o.output;
        m_touchWriting[pending.id] = {w.touch, answer, answer ? StrokeKey(id, w.strokesId) : std::string(), w.touchPicture && w.touchPicture->inside}; // the user may draw on while it is written
        [](Microsoft::UI::Dispatching::DispatcherQueue dispatcher, Microsoft::UI::Dispatching::DispatcherQueueHandler over, std::shared_ptr<Written> written,
           std::wstring path, std::shared_ptr<EngineJob> job, EngineImage source, PostOptions post, std::string options, std::string name, PixelSize sourceSize,
           OutputFormat format, int32_t jpegQuality, bool greyAsGrey, std::vector<std::wstring> sidecars, bool saveAs,
           PixelSize bucket, PixelSize back, int8_t knownBw, SkinWork skin, srup_ai_use aiUse, std::shared_ptr<std::atomic<int>> writers) -> fire_and_forget {
            ++*writers;
            try
            {
                co_await resume_background();
            }
            catch (...) // still in WriteResult, which looks at this next
            {
                --*writers;
                written->noThread = true;
                co_return;
            }
            EngineApi const& api = Ctx().engine;
            // Out of memory here (a large result while other files are prepared) fails this file only: the window
            // always hears of the write, so the run goes on.
            EngineError& e = written->e;
            srup_record* record = nullptr;
            bool& skinFailed = written->skinFailed;
            try
            {
                std::vector<uint8_t> rgb;
                if (post.colorFix == ColorFix::AdaIN) post.stats = MeasureColorStats(*job);
                skinFailed = !skin.Make(post).Ok();
                if (skin.Wanted() && !skinFailed) options = WithSkinRecord(options, skin.level, post.color.skin);
                // A black-and-white source (toned prints included) gives a one-channel result: Rec. 601 luma of the composed
                // RGB. The model's output on such a picture is not exactly neutral, and a tone is dropped on purpose. Not when a
                // colorizer has given the picture new colours.
                bool toGrey = false;
                if (greyAsGrey)
                {
                    srup_image const* const src = source.get();
                    int32_t const sw = api.srup_image_width(src), sh = api.srup_image_height(src);
                    toGrey = knownBw >= 0 ? knownBw == 1 : IsBlackAndWhite(api.srup_image_rgb8(src), sw, sh, size_t(sw) * 3);
                }
                int32_t width = job->Grid().output_width, height = job->Grid().output_height;
                // Of a photo that something edited, before the upscale or after it, this too is made of the result in float.
                bool const edited = job->Edited() || post.color.Active();
                // The resize back needs the three channels: then the one channel is made after it.
                bool const greyLast = toGrey && (!edited || back.w > 0);
                std::vector<uint8_t> grey;
                if (edited) e = ComposeEdited(*job, post, bucket, toGrey && !greyLast, width, height, toGrey && !greyLast ? grey : rgb);
                else e = ComposeResult(*job, post, rgb);
                if (e.Ok() && bucket.w > 0)
                {
                    if (!edited && (uint32_t(width) != bucket.w || uint32_t(height) != bucket.h))
                    {
                        rgb = ResampleBox8(rgb.data(), width, height, size_t(width) * 3, 3, {0, 0, width, height}, int32_t(bucket.w), int32_t(bucket.h));
                        width = int32_t(bucket.w);
                        height = int32_t(bucket.h);
                    }
                    // The result is exactly the bucket, or nothing is written.
                    if (uint32_t(width) != bucket.w || uint32_t(height) != bucket.h || rgb.size() + grey.size() * 3 != size_t(width) * height * 3)
                    {
                        e.status = SRUP_E_INTERNAL;
                        e.message = "the result is not the size of its bucket";
                    }
                }
                if (e.Ok() && back.w > 0 && (uint32_t(width) != back.w || uint32_t(height) != back.h))
                {
                    rgb = ResizeRgb8(rgb.data(), width, height, {0, 0, double(width), double(height)}, int32_t(back.w), int32_t(back.h));
                    width = int32_t(back.w);
                    height = int32_t(back.h);
                }
                if (e.Ok() && greyLast)
                {
                    LumaFromRgb(rgb.data(), width, height, size_t(width) * 3, grey);
                    rgb.clear();
                    rgb.shrink_to_fit();
                }
                if (e.Ok()) // every result carries the record: PNG in a text chunk, JPEG and WebP in the XMP packet
                {
                    srup_record_extra x{};
                    api.srup_record_extra_init(&x);
                    x.app_version = kAppVersion;
                    x.source_name = name.c_str();
                    char const* sha = api.srup_image_sha256(source.get());
                    x.source_sha256 = sha && *sha ? sha : nullptr;
                    x.source_width = int32_t(sourceSize.w);
                    x.source_height = int32_t(sourceSize.h);
                    x.options_json = options.c_str();
                    e = CaptureError(api, api.srup_job_record(job->Get(), &x, &record));
                }
                if (e.Ok())
                {
                    srup_image_write_options pw{};
                    api.srup_image_write_options_init(&pw);
                    pw.path = path.c_str();
                    pw.file_type = format == OutputFormat::Jpeg ? SRUP_FILE_TYPE_JPEG
                                   : format == OutputFormat::Webp ? SRUP_FILE_TYPE_WEBP
                                                                  : SRUP_FILE_TYPE_PNG;
                    pw.jpeg_quality = jpegQuality;
                    pw.width = width;
                    pw.height = height;
                    pw.format = grey.empty() ? SRUP_FORMAT_RGB8 : SRUP_FORMAT_GRAY8;
                    pw.pixels = grey.empty() ? rgb.data() : grey.data();
                    pw.stride = size_t(pw.width) * (grey.empty() ? 3 : 1);
                    pw.record = record;
                    pw.flags = saveAs ? SRUP_WRITE_OVERWRITE : 0;
                    pw.metadata_source = source.get(); // the source's metadata goes with the result (UI design 6)
                    pw.ai_use = aiUse;
                    e = CaptureError(api, api.srup_image_write(&pw));
                }
                rgb.clear();
                rgb.shrink_to_fit();
                grey.clear();
                grey.shrink_to_fit();
                if (e.Ok() && !sidecars.empty()) written->copied = CopySidecars(sidecars, std::filesystem::path(path).parent_path().wstring());
            }
            catch (...)
            {
                e = CaughtError();
            }
            if (record) api.srup_record_destroy(record);
            written->done = true;
            --*writers;
            TellWindow(dispatcher, over);
        }(DispatcherQueue(), over, written, path, w.job, w.file ? w.file : w.source, post, options, name, sourceSize, format, jpegQuality,
          greyAsGrey, std::move(sidecars), saveAs, bucket, saved, knownBw, SkinFor(id), aiUse, m_writers);
        if (written->noThread) throw std::bad_alloc();
        pending.handedOver = true;
    }

    // The soft parts could not be laid on the result: it is written without any, once the faces are there that lay in them. That is no failure of the file
    // (design rule: a line says so). false: it cannot be done. Never for a result of a rented GPU, which has none: this would run the engine here.
    bool MainWindow::WriteWithoutSoft(uint64_t id, uint64_t pendingId, std::wstring const& path, std::wstring const& key, OutputFormat format, bool saveAs, uint64_t job)
    {
        auto const it = m_work.find(id);
        if (m_closing || !m_queue.Find(id) || it == m_work.end() || it->second.rented || it->second.key != key || !SoftBreaks(id, job)) return false;
        WithRedraw(id, [this, id, pendingId, path, key, format, saveAs](EngineError const& drawn) {
            if (!drawn.Ok()) return OnResultWritten(id, pendingId, path, key, drawn, saveAs, true, {});
            m_writesPending.erase(pendingId);
            m_touchWriting.erase(pendingId);
            m_outputWriting.erase(pendingId);
            if (m_ultraWrites.erase(pendingId)) m_ultraWrites.insert(m_writeCounter + 1);
            try
            {
                WriteResult(id, path, format, saveAs);
            }
            catch (...) // nothing is written
            {
                if (m_ultraWrites.erase(m_writeCounter)) m_ultraWrites.insert(pendingId);
                OnResultWritten(id, pendingId, path, key, CaughtError(), saveAs, true, {});
            }
        });
        return true;
    }

    // Whatever is thrown here: for a result of a rented GPU the next one is taken, and its machine hears of this one.
    void MainWindow::OnResultWritten(uint64_t id, uint64_t pendingId, std::wstring const& path, std::wstring const& key, EngineError const& e, bool saveAs, bool whole,
                                     SidecarCopy const& sidecars)
    {
        bool const ofRemote = !saveAs && id == m_remoteWriting; // MainWindow.Remote.cpp
        try
        {
            TakeWritten(id, pendingId, path, key, e, saveAs, whole, sidecars);
        }
        catch (...)
        {
            if (!ofRemote) throw;
            // On the disk, but the names could not be noted: it still counts as one that is only in memory, and is asked about.
            if (QueueItem* const item = m_queue.Find(id); item && item->state == ItemState::Saving) item->state = ItemState::Failed;
        }
        if (ofRemote) OnRemoteWritten(id, e);
    }

    void MainWindow::TakeWritten(uint64_t id, uint64_t pendingId, std::wstring const& path, std::wstring const& key, EngineError const& e, bool saveAs, bool whole,
                                 SidecarCopy const& sidecars)
    {
        m_writesPending.erase(pendingId);
        auto const written = m_touchWriting.extract(pendingId);
        auto const size = m_outputWriting.extract(pendingId);
        std::optional<OutputSettings> const output = size.empty() ? std::nullopt : std::optional(size.mapped());
        if (m_closing) return;
        QueueItem* item = m_queue.Find(id);
        if (m_ultraWrites.erase(pendingId)) // the row is that of the upscale without it
        {
            if (item && e.Ok() && !written.empty() && written.mapped().touch) m_touchResults[id].written = written.mapped().touch, m_touchResults[id].writtenPath = path;
            return UltraWritten(id, path, key, e);
        }
        bool const faces = WantsSmallFaces(id); // (as it was begun: the state below ends that)
        bool const soft = SoftFailed(id);
        if (item && e.Ok() && !written.empty())
        {
            TouchResult& result = m_touchResults[id];
            result.known = true;
            result.last = written.mapped().touch;
            // An earlier file may have the one that waits for Advanced; but not when this one took its place.
            if (SamePath(result.openedPath, path)) result.opened = nullptr;
            if (result.last || !TouchKept(id) || SamePath(result.writtenPath, path)) result.written = result.last, result.writtenPath = path;
            // `saved` is of the file that the row points to: Save as may have written another one.
            if (!saveAs || (item->state == ItemState::Finished && !UltraKey(key)) || (item->state == ItemState::Saved && SamePath(item->outputPath, path)))
            {
                result.saved = result.last;
                result.inside = written.mapped().inside;
                KeepAnswer(id, result, written.mapped().answer, written.mapped().answerKey);
            }
        }
        auto work = m_work.find(id);
        bool const uncolored = e.Ok() && work != m_work.end() && work->second.colorizeFailed;
        bool const ofUltra = saveAs && UltraKey(key);
        if (saveAs)
        {
            if (ofUltra && e.Ok())
                if (auto const lost = m_ultraUnsaved.find(id); lost != m_ultraUnsaved.end() && lost->second == key) m_ultraUnsaved.erase(lost);
            if (uncolored)
                ShowMessage(hstring(std::wstring(StrF(L"MsgSavedAs", {path})) + L". " + std::wstring(Str(L"MsgColorizeFailed"))), InfoBarSeverity::Warning);
            else if (e.Ok() && work != m_work.end() && work->second.faces.failed && faces)
                ShowMessage(hstring(std::wstring(StrF(L"MsgSavedAs", {path})) + L". " + std::wstring(Str(L"SmallFacesFailed"))), InfoBarSeverity::Warning);
            else if (e.Ok() && soft)
                ShowMessage(hstring(std::wstring(StrF(L"MsgSavedAs", {path})) + L". " + std::wstring(Str(L"SoftFacesFailed"))), InfoBarSeverity::Warning);
            else if (e.Ok()) ShowMessage(StrF(L"MsgSavedAs", {path}), InfoBarSeverity::Success);
            else ShowMessage(StrF(L"MsgSaveFailed", {FileNameOf(path), std::wstring(to_hstring(e.message))}), InfoBarSeverity::Error);
            // A paid result that is not whole in the file is not saved yet: it stays, and closing the window asks.
            if (item && e.Ok() && whole && !ofUltra && (item->state == ItemState::Finished || item->state == ItemState::Failed || UnsavedRented(id))) // (of Ultra upscale: the row is that of the upscale without it)
            {
                std::wstring file = path, made = key; // copied before anything says Saved: there may be no memory for it
                item->state = ItemState::Saved;
                item->resultOutput = output;
                item->outputPath.swap(file);
                item->resultKey.swap(made); // it may have got strokes since it was finished
                item->error.clear();        // of a result that could not be written before
                RefreshRow(id);
            }
            else if (item && e.Ok() && item->state == ItemState::Saved && SamePath(item->outputPath, path)) item->resultKey = key, item->resultOutput = output; // written over
            return;
        }
        bool const ofRun = m_runWrites.erase(id) > 0;
        if (ofRun) m_pipeline.Written(id);
        bool const ofRemote = id == m_remoteWriting; // of a rented GPU (MainWindow.Remote.cpp)
        if (auto started = m_writeStarted.find(id); started != m_writeStarted.end())
        {
            if (e.Ok())
            {
                m_writeSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started->second).count();
                ++m_writesMeasured;
            }
            m_writeStarted.erase(started);
        }
        if (!item)
        {
            if (ofRun) PumpRun();
            return;
        }
        // The report reads the settings: for a remote result those it was made with.
        auto const report = [&](char const* status) {
            if (ofRun || !ofRemote) AppendReport(id, status, item->error); // of a cancelled run too
            if (!ofRemote || !m_remoteNow) return;
            WithOptions const its(Ctx().settings, m_remoteNow->options, m_remoteNow->file, RemoteBackend() == RemoteMode::Test);
            AppendReport(id, status, item->error);
        };
        if (e.Ok())
        {
            std::wstring file = path, made = key; // copied before anything says Saved: there may be no memory for it
            item->state = ItemState::Saved;
            item->outputPath.swap(file);
            item->resultKey.swap(made);
            item->resultOutput = output;
            item->doneEarlier = false;
            item->error.clear();
            item->detail = work != m_work.end() && work->second.automatic ? AutoDetail(work->second.plan) : std::wstring();
            ReportSidecars(id, sidecars);
            if (uncolored)
            {
                item->error = std::wstring(Str(L"NotColorized")) + (item->error.empty() ? L"" : L"; ") + item->error;
                ShowMessage(Str(L"MsgColorizeFailed"), InfoBarSeverity::Warning);
            }
            if (work != m_work.end())
            {
                std::wstring missing;
                if (work->second.faces.failed && faces) missing = Str(L"NotSmallFaces");
                if (soft) missing += (missing.empty() ? L"" : L"; ") + std::wstring(Str(L"NotSoftFaces"));
                if (auto const& layer = work->second.redrawn; StrokesLeftOut(work->second) || (layer && (layer->Failed() || layer->For().off || layer->For().tooLarge)))
                    missing += (missing.empty() ? L"" : L"; ") + std::wstring(Str(L"NotAllRedrawn"));
                if (!missing.empty()) item->error = missing + (item->error.empty() ? L"" : L"; ") + item->error;
            }
            if (work != m_work.end() && work->second.skinFailed) item->error = std::wstring(Str(L"NotSkinTones")) + (item->error.empty() ? L"" : L"; ") + item->error;
            if (ofRemote && m_remoteNow && m_remoteNow->without.Asked())
                item->error = std::wstring(StrF(L"RemoteLeftOutNote", {GpuStepsText(m_remoteNow->without.Asked())})) + (item->error.empty() ? L"" : L"; ") + item->error;
            report("saved");
        }
        else if ((e.Cancelled() || e.noModel) && !ofRemote && !(work != m_work.end() && work->second.rented)) // (a paid one has to count as not saved: UnsavedRented)
            item->state = ItemState::Cancelled; // what was still to be drawn for it was (WriteWithoutSoft); its tiles are kept
        else
        {
            item->state = ItemState::Failed;
            item->error = StrF(L"ErrorWrite", {std::wstring(to_hstring(e.message))});
            report("failed");
        }
        // Two in a row that the disk did not take: it is full, say. The rest would be upscaled in vain, and stay in memory.
        if (ofRun) m_writesFailed = e.Ok() ? 0 : m_writesFailed + (e.status == SRUP_E_IO || e.status == SRUP_E_NOT_FOUND);
        RefreshRow(id);
        UpdateRunProgress();
        // A file that is not shown gives back the memory of its tiles; it is shown from its saved PNG later.
        if (e.Ok() && id != m_current && !(m_running && id == m_runItem) && !ColoringOf(id) && !PassOf(id) && !RedrawWaited(id)) m_work.erase(id);
        ShowAsNow(id);
        if (id == m_current) SyncAfter();
        UpdateUpscaleUi();
        if (ofRun && m_writesFailed >= 2)
        {
            if (m_split && m_remoteRunning && !m_remoteStopping) StopRemoteRun(); // its results would go to the same disk
            CancelRun();
            ShowMessage(StrF(L"MsgRunNotWritten", {std::wstring(to_hstring(e.message))}), InfoBarSeverity::Error);
        }
        else if (ofRun) PumpRun(); // its place in flight is free: the next file can be decoded
    }

    bool MainWindow::CurrentViewOnly() const
    {
        QueueItem const* item = const_cast<Queue&>(m_queue).Find(m_current);
        return item && item->viewOnly;
    }

    bool MainWindow::CanSaveCurrent() const
    {
        if (m_playerItem != 0 && m_playerItem == m_current) return false; // a still of a video is not saved as a picture
        auto it = m_work.find(m_current);
        if (it == m_work.end() || !it->second.job || it->second.key != JobKey() || JobWaits(it->second)) return false; // of another touch-up, still
        // 16x has what is redrawn in its tiles: until its second pass is made of that, it is not the result.
        if (it->second.first && const_cast<MainWindow*>(this)->RedrawLacks(m_current, false)) return false;
        return it->second.job->TilesDone() == it->second.job->Grid().tile_count;
    }

    // Save as (UI design 6): the result shown, with the current operations, wherever the user chooses.
    void MainWindow::OnSaveAsClick(IInspectable const&, RoutedEventArgs const&)
    {
        EndEdits(); // its tiles may be others then
        if (!CanSaveCurrent()) return;
        bool const simple = Simple(m_current); // now: a file under way may be finished while the dialog is open
        QueueItem* item = m_queue.Find(m_current);
        if (!item) return;
        uint64_t const id = m_current;
        std::shared_ptr<EngineJob> const job = m_work.at(id).job;
        auto& s = Ctx().settings;
        std::set<std::wstring> none;
        std::wstring automatic;
        if (m_work.at(m_current).rented) // a result of the stand-in for vast.ai says so in its name, as when it is saved by itself
        {
            WithOptions const its(s, InEffect(id), FileChoiceOf(s), RemoteBackend() == RemoteMode::Test);
            automatic = ResultPathFor(*item, none);
        }
        else automatic = ResultPathFor(*item, none, IsUltra(m_work.at(m_current)));
        std::wstring suggested = FileNameOf(automatic);
        if (suggested.empty()) suggested = FileNameOf(OutputPathFor(*item, Ctx().settings, FileExists, none)); // a pasted picture, and Windows names no folder for it
        // The last folder chosen; before that, where Upscale saves the result.
        std::wstring folder = s.lastSaveFolder;
        if (folder.empty()) folder = std::filesystem::path(automatic).parent_path().wstring();
        // The three types (in the order of OutputFormat), the one set in Settings selected; the extension of the chosen
        // name decides what is written.
        std::vector<FileFilter> const filters = {{std::wstring(Str(L"FilterPng")), L"*.png"},
                                                 {std::wstring(Str(L"FilterJpeg")), L"*.jpg;*.jpeg"},
                                                 {std::wstring(Str(L"FilterWebp")), L"*.webp"}};
        std::wstring path = PickSaveFile(m_hwnd, std::wstring(Str(L"SaveAsTitle")), filters, folder, suggested,
                                         std::wstring(OutputExtension(s.outputFormat) + 1), unsigned(s.outputFormat) + 1);
        if (path.empty()) return;
        OutputFormat format = s.outputFormat;
        if (!OutputFormatOfPath(path, format)) path += OutputExtension(format); // the dialog allows only these; to be safe
        s.lastSaveFolder = std::filesystem::path(path).parent_path().wstring();
        // While the dialog was open the window went on: a folder added before may have replaced the queue.
        if (auto const it = m_work.find(id); id != m_current || it == m_work.end() || it->second.job != job || !CanSaveCurrent())
        {
            ShowMessage(StrF(L"MsgSaveFailed", {FileNameOf(path), std::wstring(Str(L"ErrorResultGone"))}), InfoBarSeverity::Error);
            return;
        }
        // A colour adapter's colours may have to be made first (seconds on the card, with progress and Cancel).
        WithColors(id, [this, id, path, format, simple](EngineError const& e) {
            if (e.Ok() && simple == Simple(id)) // (else Advanced was switched: it would be another picture)
            {
                try
                {
                    WriteResult(id, path, format, true);
                }
                catch (...) // nothing is written
                {
                    EngineError const failed = CaughtError();
                    try
                    {
                        ShowMessage(StrF(L"MsgSaveFailed", {FileNameOf(path), std::wstring(to_hstring(failed.message))}), InfoBarSeverity::Error);
                    }
                    catch (...) // no memory for the words
                    {
                    }
                }
            }
            else if (e.Ok() || e.Cancelled()) ShowMessage(StrF(L"MsgSaveCancelled", {FileNameOf(path)}), InfoBarSeverity::Informational);
            else ShowMessage(StrF(L"MsgSaveFailed", {FileNameOf(path), std::wstring(ColoringErrorText(e))}), InfoBarSeverity::Error);
        });
    }

    // ---- Restore colors ----------------------------------------------------------------------------------------

    // The operations after the model for one file: the settings', plus its colour transform when Restore colors is on (Recover
    // tones comes before the model: HealJob).
    // Without an estimate yet, the transform is left off and one is asked for (the view is composed again when it
    // comes); `wait` makes it here and now instead (writing, copying: about 30-65 ms on the CPU). A colour adapter's
    // colours and the pass of a tone or restoration adapter take seconds and are never made here: writing and copying see
    // to them first (WithColors).
    UpscaleOptions MainWindow::OptionsFor(uint64_t id)
    {
        QueueItem const* item = m_queue.Find(id);
        if (item && item->kind == ItemKind::Video) return VideoFrameOptions(InEffect(id));
        UpscaleOptions o = InEffect(id);
        if (Simple(id)) return o; // no colors, whatever a job from before has
        // Colours that were left out of a remote result: not done here either, as long as the choice is the same.
        if (auto const w = m_work.find(id); w != m_work.end() && w->second.job && !w->second.colorLeftOut.empty() && w->second.colorLeftOut == ColorSetting(o))
            o.colorRestore = ColorRestoreMode::Never;
        if (auto const it = m_work.find(id); it != m_work.end() && it->second.job && it->second.greyed && !GuidedIn(o))
        {
            // Its upscale is of the black-and-white copy: whatever is chosen during its run, it is finished as it was begun.
            o.colorRestore = it->second.options.colorRestore;
            o.colorModel = it->second.options.colorModel;
        }
        else if (it != m_work.end() && it->second.job && (!it->second.paintId.empty() || PainterIn(o)))
        {
            // The colours are in the tiles, or are not to be: the same.
            o.colorRestore = it->second.options.colorRestore;
            o.colorModel = it->second.options.colorModel;
            o.colorInput = it->second.options.colorInput;
            if (it->second.touchPicture && it->second.touchPicture->strengthInside) o.recolorStrength = it->second.options.recolorStrength; // so is this
        }
        return o;
    }

    PostOptions MainWindow::PostFor(uint64_t id, bool wait)
    {
        PostOptions post = PostBeforeSkin(id, wait);
        if (!wait) post.color.skin = SkinShown(id, post);
        return post;
    }

    PostOptions MainWindow::PostBeforeSkin(uint64_t id, bool wait, double const* contrast)
    {
        UpscaleOptions o = OptionsFor(id);
        if (contrast) o.contrast = *contrast;
        if (auto made = m_work.find(id); made != m_work.end() && made->second.job) o.resize = made->second.options.resize; // Auto leaves Sharpen off
        PostOptions post = PostOptionsFrom(o);
        auto it = m_work.find(id);
        if (it == m_work.end()) return post;
        ItemWork& w = it->second;
        post.redrawn = w.redrawn; // (nothing of it for the second pass of 16x, which has it in its tiles: another job)
        if (!wait) EnsurePasses(id);
        for (Pass const& pass : PassesFor(id, wait))
            if (auto const made = w.fields.find(pass.key); made != w.fields.end() && pass.adapter->info.kind == SRUP_ADAPTER_RESTORE)
                AddPass(post.color, pass, made->second, o, RestoredWeight(o, w, wait));
        if (w.touchPicture) post.color.hints = w.touchPicture->hints;
        if (o.colorRestore == ColorRestoreMode::Never) return post;
        ColorKind const kind = ColorKindOf(o.colorModel);
        if (Painted(w))
        {
            if (w.painted) AddPaint(post.color, w, w.painted, nullptr, o);
            post.waveletLightness = true;
        }
        if (kind == ColorKind::Missing || kind == ColorKind::Restorer || kind == ColorKind::Painter) return post; // not installed: no colour step, and no other model instead
        if (kind == ColorKind::Adapter)
        {
            Adapters::Entry const* adapter = AdapterFor(id);
            if (!adapter) return post;
            if (auto chroma = w.chroma.find(ColorKey(id, adapter->info.id)); chroma != w.chroma.end()) post.color.chroma = chroma->second;
            else if (wait) return post;
            else
            {
                EnsureColorEstimate(id);
                if (ColorsToCome(id, w)) post.sharpen = 0; // the last step, once: after the colours
                if (!PreviewColors(id, w, post.color)) return post; // the viewer's, until they are there
            }
            post.color.colorize = Ctx().engine.srup_colorize_apply;
            post.color.weight = AdapterWeight(o, *adapter, w);
            bool const guided = adapter->info.kind == SRUP_ADAPTER_GUIDED;
            post.color.keepTint = guided ? 0 : o.keepTint;
            post.color.grey = guided && !w.greyed; // chosen while the upscale was under way
            if (guided && o.contrast > 0)
                if (auto const first = w.fields.find(ColorKey(id, adapter->info.id)); first != w.fields.end())
                    post.color.curve = first->second, post.color.contrast = o.contrast;
            return post;
        }
        if (std::string const colorizer = SelectedColorizer(); !colorizer.empty())
        {
            // Colorize: the chroma of the picture by the selected colorizer, made when it was prepared or now.
            int32_t const device = ColorizeDevice();
            if (device < 0) return post;
            std::string const key = ColorKey(id, colorizer);
            auto chroma = w.chroma.find(key);
            if (chroma == w.chroma.end() && (!wait || !w.input))
            {
                EnsureColorEstimate(id);
                return post;
            }
            // Before the colorizer runs: when it cannot, WriteResult asks whether the picture was to be coloured.
            BwResidue(w);
            if (chroma == w.chroma.end())
            {
                EngineError failed;
                EngineImage const seen = w.toned ? HealedImage(Ctx().engine, w.input, w.toned, failed) : w.input;
                ChromaMap made = seen ? m_colorizers->Predict(colorizer, device, seen.get()) : nullptr;
                if (!made) return post;
                chroma = w.chroma.emplace(key, std::move(made)).first;
            }
            post.color.colorize = Ctx().engine.srup_colorize_apply;
            post.color.chroma = chroma->second;
            post.color.weight = ColorizeWeight(o.colorRestore, BwResidue(w));
            post.color.keepTint = o.keepTint;
            return post;
        }
        if (!m_colorModels) return post;
        ColorModels::Entry const* model = m_colorModels->Find(o.colorModel);
        if (!model) return post;
        ColorEstimate const* color = FindEstimate(w.colors, model->id);
        if (!color)
        {
            if (!wait || !w.input)
            {
                EnsureColorEstimate(id);
                return post;
            }
            m_colorModels->PredictAll(w.input.get(), Ctx().settings.threadCount, w.colors);
            color = FindEstimate(w.colors, model->id);
            if (!color) return post;
        }
        post.color.apply = Ctx().engine.srup_color_apply;
        post.color.transform = color->transform;
        post.color.weight = ColorWeight(o.colorRestore, *color);
        post.color.keepTint = o.keepTint;
        return post;
    }

    std::string MainWindow::SelectedColorizer() const
    {
        std::string const& id = Ctx().settings.options.colorModel;
        return m_colorizers && m_colorizers->Find(id) ? id : std::string();
    }

    // The first of the cards the upscaler uses; -1 without one (the colorizers need a graphics card).
    int32_t MainWindow::ColorizeDevice() const
    {
        GpuChoice const gpus = ChosenGpus();
        return gpus.devices.empty() ? -1 : gpus.devices.front();
    }

    bool MainWindow::ColorReady(uint64_t id, ItemWork const& w)
    {
        if (Adapters::Entry const* adapter = AdapterFor(id)) return w.chroma.count(ColorKey(id, adapter->info.id)) > 0;
        if (std::string const colorizer = SelectedColorizer(); !colorizer.empty()) return w.chroma.count(ColorKey(id, colorizer)) > 0;
        if (SelectedColorKind() == ColorKind::Painter) return Painted(w) && w.painted;
        if (Adapters::Entry const* restorer = SelectedRestorer()) return w.fields.count(ColorKey(id, restorer->info.id)) > 0;
        return SelectedColor(w) != nullptr;
    }

    srup_app::ColorEstimate const* MainWindow::SelectedColor(ItemWork const& w) const
    {
        if (SelectedColorKind() != ColorKind::Model) return nullptr;
        ColorModels::Entry const* model = m_colorModels->Find(Ctx().settings.options.colorModel);
        return model ? FindEstimate(w.colors, model->id) : nullptr;
    }

    // Makes the colour estimates of a prepared file in the background (every model's), when Restore colors is on and
    // the file has none for the selected model.
    void MainWindow::EnsureColorEstimate(uint64_t id)
    {
        UpscaleOptions const o = OptionsFor(id);
        EnsurePasses(id);
        if (o.colorRestore == ColorRestoreMode::Never) return;
        ColorKind const kind = ColorKindOf(o.colorModel);
        if (kind == ColorKind::Adapter && id == m_current) ColorShown();
        if (kind == ColorKind::Adapter || kind == ColorKind::Painter || kind == ColorKind::Missing) return;
        if (std::string const colorizer = SelectedColorizer(); !colorizer.empty())
        {
            // Colorize: the selected colorizer's chroma, on the card in the background (its first use loads it).
            auto it = m_work.find(id);
            int32_t const device = ColorizeDevice();
            if (it == m_work.end() || !it->second.input || it->second.colorizing || device < 0) return;
            ItemWork& w = it->second;
            std::string const key = ColorKey(id, colorizer);
            if (w.chroma.count(key)) return;
            Engine::Fields tone; // with Recover tones on it looks at the picture healed, so after that pass
            if (Adapters::Entry const* const pass = TonePass(id))
            {
                auto const made = w.fields.find(pass->info.id);
                if (made == w.fields.end()) return;
                tone = made->second;
            }
            w.colorizing = true;
            [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, uint64_t id, std::shared_ptr<Colorizers> colorizers,
               std::string colorizer, std::string key, Engine::Fields tone, int32_t device, double residue, EngineImage input) -> fire_and_forget {
                co_await resume_background();
                EngineError failed;
                ChromaMap chroma;
                try
                {
                    EngineImage const seen = tone ? HealedImage(Ctx().engine, input, tone, failed) : input;
                    if (seen) chroma = colorizers->Predict(colorizer, device, seen.get());
                    if (residue < 0)
                    {
                        EngineApi const& api = Ctx().engine;
                        int32_t const iw = api.srup_image_width(input.get()), ih = api.srup_image_height(input.get());
                        residue = MeasureBlackAndWhite(api.srup_image_rgb8(input.get()), iw, ih, size_t(iw) * 3).residue;
                    }
                }
                catch (...) // no memory: as a colorizer that failed
                {
                }
                dispatcher.TryEnqueue([weak, id, input, chroma, colorizer, key, residue] {
                    auto self = weak.get();
                    if (!self || self->m_closing) return;
                    auto it = self->m_work.find(id);
                    if (it == self->m_work.end()) return;
                    ItemWork& w = it->second;
                    w.colorizing = false;
                    if (w.input != input) return self->EnsureColorEstimate(id); // another job meanwhile: its own chroma, if it lacks it
                    if (w.bwResidue < 0) w.bwResidue = residue;
                    if (chroma) w.chroma.try_emplace(key, chroma);
                    if (id == self->m_current) self->SyncAfter();
                    // Another colorizer chosen while this one ran, or Recover tones switched: its chroma now.
                    std::string const now = self->SelectedColorizer();
                    if (chroma || now != colorizer || self->ColorKey(id, now) != key) self->EnsureColorEstimate(id);
                });
            }(get_weak(), DispatcherQueue(), id, m_colorizers, colorizer, key, tone, device, w.bwResidue, w.input);
            return;
        }
        EstimateColors(id);
    }

    // Every colour model's estimate of a prepared file, in the background: for the one selected, or for what Auto weighs of a
    // restoration adapter (the first one's).
    void MainWindow::EstimateColors(uint64_t id)
    {
        if (!m_colorModels) return;
        auto it = m_work.find(id);
        if (it == m_work.end() || !it->second.input || it->second.colorPredicting) return;
        ItemWork& w = it->second;
        ColorModels::Entry const* model = SelectedColorKind() == ColorKind::Restorer ? m_colorModels->Detector() : m_colorModels->Find(Ctx().settings.options.colorModel);
        if (!model || FindEstimate(w.colors, model->id)) return;
        w.colorPredicting = true;
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, uint64_t id,
           std::shared_ptr<ColorModels const> models, ColorEstimates have, int32_t threads, EngineImage input) -> fire_and_forget {
            co_await resume_background();
            auto made = std::make_shared<ColorEstimates>(std::move(have));
            try
            {
                models->PredictAll(input.get(), threads, *made);
            }
            catch (...) // no memory
            {
            }
            dispatcher.TryEnqueue([weak, id, input, made] {
                auto self = weak.get();
                if (!self || self->m_closing) return;
                auto it = self->m_work.find(id);
                if (it == self->m_work.end()) return;
                ItemWork& w = it->second;
                w.colorPredicting = false;
                if (w.input != input) return self->EnsureColorEstimate(id); // another job meanwhile: its own estimates, if it lacks them
                size_t const had = w.colors.size();
                for (auto const& [modelId, e] : *made) w.colors.try_emplace(modelId, e);
                if (w.colors.size() == had) return; // it failed: SyncAfter would ask for it again at once, and so without end
                if (id == self->m_current) self->SyncAfter();
                self->EnsurePasses(id); // now it is known whether the photo gets its colours restored
            });
        }(get_weak(), DispatcherQueue(), id, m_colorModels, w.colors, Ctx().settings.threadCount, w.input);
    }

    // ---- the viewer's "after" side -----------------------------------------------------------------------------

    // Rebuilds the "after" side when what it shows has changed: another file, another job, other operations, other strokes.
    void MainWindow::SyncAfter()
    {
        if (!m_renderer || m_closing) return;
        ChainResult(m_current);
        DrawLayers(); // first: a job takes them from there
        DrawMasks();
        if (SyncRedraw(m_current) != RedrawNext::Comes && RedrawWaited(m_current)) // whoever waits goes on, but not from in here
            DispatcherQueue().TryEnqueue([weak = get_weak(), id = m_current] {
                if (auto self = weak.get(); self && self->RedrawWaited(id)) self->StepRedraw(id);
            });
        SyncAfterTiles();
        ShowRedrawn();
        AfterSettles();
        ShowLaid();
        AdjustSettles();
    }

    // Whether the photo's saved file is its upscale as the settings are now, but perhaps for the touch-up: the viewer lays that over it. `saved`: the
    // one that is in the file.
    bool MainWindow::SavedShows(QueueItem const& item, TouchStatePtr* saved) const
    {
        if (item.state != ItemState::Saved || item.outputPath.empty()) return false;
        TouchStatePtr const now = TouchOf(item.id);
        auto const known = m_touchResults.find(item.id);
        TouchStatePtr was = item.resultKey == JobKey(item.id) ? now : known != m_touchResults.end() ? known->second.saved : nullptr;
        if (item.resultKey != JobKeyBase(item.id) + TouchPart(was, InEffect(item.id))) return false;
        if (saved) *saved = std::move(was);
        return true;
    }

    void MainWindow::SyncAfterTiles()
    {
        SkinStep const skin = SkinShown(m_current, PostBeforeSkin(m_current, false));
        UpdateSkinNote();
        SyncAfterSource();
        UpscaleOptions const o = OptionsFor(m_current); // a video's still: none of the Stills group's operations
        AdjustMadeWith(o);
        std::wstring signature, place, base, colors, operationsNow;
        bool whole = false, fromFile = false; // fromFile: what is on screen is the saved file, the same picture but for the touch-up
        ItemWork* work = nullptr;
        uint64_t jobId = 0;
        double sharpen = o.sharpen;
        std::wstring looks;
        QueueItem const* item = m_queue.Find(m_current);
        if (m_image && item && HasImage(m_view))
        {
            if (auto it = m_work.find(m_current); it != m_work.end() && it->second.job && it->second.key == JobKey()) work = &it->second;
            signature = std::to_wstring(m_current) + L"|" + std::to_wstring(int64_t(m_view.imageW)) + L"x" + std::to_wstring(int64_t(m_view.imageH)) + L"|";
            place = signature;
            // Another touch-up makes another job but the same base: what is on screen stays until the tiles that are others are there. (TouchShow lays
            // the difference on.)
            if (SavedShows(*item))
            {
                std::wstring const file = signature + L"saved|" + item->outputPath;
                fromFile = m_after && m_afterBase == file;
                if (!work) signature = file;
            }
            if (work) signature += work->base + L"|" + std::to_wstring(work->family);
            base = signature;
            if (work) signature += L"|" + std::to_wstring(jobId = work->job->Id());
            // Its own job is still being made: soon, or after an adapter's pass, and until then only another touch-up leaves the picture as it is.
            if (work && JobWaits(*work) && m_after && place == m_afterPlace && (base == m_afterBase || fromFile || (InputsReady(m_current, *work) && !work->healFailed)))
            {
                m_afterWhole = false;
                return;
            }
            // The same for what is redrawn of it, a moment later: without that the new detail would go and come again.
            if (work && LayerComes(*work) && m_after && place == m_afterPlace && base == m_afterBase)
            {
                m_afterWhole = false;
                return;
            }
            // Another version of the same picture with every tile there: the one shown stays until its patches replace it.
            whole = work && !JobWaits(*work) && m_after && place == m_afterPlace && work->job->TilesDone() == work->job->Grid().tile_count;
            if (work && ColorsToCome(m_current, *work)) sharpen = 0; // as PostFor
            operationsNow = L"|" + std::to_wstring(o.fidelity) + L"," + std::to_wstring(sharpen) + L"," +
                            std::to_wstring(int(o.sharpenMethod)) + L"," + std::to_wstring(int(o.colorFix)) + L"," +
                            std::to_wstring(int(o.colorRestore)) + L"," + FromUtf8(o.colorModel) + L"," + std::to_wstring(o.keepTint) + L"," +
                            std::to_wstring(o.contrast) + L"," + std::to_wstring(o.recolorStrength) + L"," + std::to_wstring(o.filmGrain);
            signature += operationsNow;
            looks = std::to_wstring(int(o.colorRestore)) + L"," + FromUtf8(o.colorModel) + L"," + std::to_wstring(o.keepTint) + L"," + std::to_wstring(o.recolorStrength);
            size_t const own = signature.size();
            if (work) signature += colors = ColorState(m_current, *work);
            size_t const skinAt = signature.size();
            if (work && skin.Active()) signature += L"|k" + skin.Key();
            size_t const skinEnds = signature.size();
            for (Pass const& pass : work ? PassesFor(m_current) : std::vector<Pass>{})
            {
                if (int32_t const kind = pass.adapter->info.kind; kind == SRUP_ADAPTER_TONE || kind == SRUP_ADAPTER_PAINT || kind == SRUP_ADAPTER_STROKES) continue; // the job's
                auto const made = work->fields.find(pass.key);
                signature += L"|p" + std::to_wstring(reinterpret_cast<uintptr_t>(made == work->fields.end() ? nullptr : made->second.get()));
            }
            // (Of the skin what was chosen: what is measured for it changes a little with each slider, and comes with the tiles.)
            looks += signature.substr(own, skinAt - own) + (skin.Active() ? L"|k" + std::to_wstring(skin.mapId) + L"," + std::to_wstring(skin.correction.level) : std::wstring()) + signature.substr(skinEnds);
        }
        // All tiles, and no colours to come but an adapter's, which are brought up to date when their step goes on.
        bool const all = work && work->job->TilesDone() == work->job->Grid().tile_count && !work->overlayPending && !work->skinMaking && !PassOf(m_current) &&
                         (colors.empty() || colors == L",c" || colors.starts_with(L",l"));
        auto canKeep = [&] {
            return all && m_afterStale.empty() && m_afterAgain.empty() && (!ComposedTogether(m_current) || m_afterStatsTiles == work->job->Grid().tile_count);
        };
        if (signature == m_afterSignature)
        {
            ComposeStale(m_current); // a tile that came while a stroke was made and taken back
            m_afterWhole = canKeep();
            if (m_afterWhole) m_afterJob = work->job;
            return;
        }
        // Only the operations changed on a job's tiles: the old side stays on screen until the new patches replace it.
        bool const keep = work && !base.empty() && base == m_afterBase;
        // "|s": Recolor strength is in the tiles already (TouchedPicture).
        wchar_t const* const inside = work && work->touchPicture && work->touchPicture->strengthInside ? L"|s" : L"";
        std::wstring const plainKey =
            base.empty() ? std::wstring() : base + L"|" + std::to_wstring(jobId) + L"|" + std::to_wstring(o.fidelity) + L"," + std::to_wstring(int(o.colorFix)) + inside;
        // Another touch-up, and nothing else: only around the tiles it has changed is anything composed again.
        auto operations = [&](std::wstring const& s, uint64_t id) { return s.substr(std::min(s.size(), base.size() + 1 + std::to_wstring(id).size())); };
        if (keep && m_after && m_afterStep.to == jobId && m_afterStep.from == m_afterJobId && o.colorFix != ColorFix::AdaIN &&
            operations(signature, jobId) == operations(m_afterSignature, m_afterJobId))
        {
            m_afterStep.to = 0;
            m_afterStale.insert(m_afterStep.changed.begin(), m_afterStep.changed.end());
            m_afterAgainTiles = 0;
            m_afterSignature = signature;
            m_afterJobId = jobId;
            if (!m_plainKey.empty())
            {
                if (m_plainKey.ends_with(L"|s") != plainKey.ends_with(L"|s")) GiveBack(std::exchange(m_afterPlain, nullptr)); // the tiles that stay would be recolored by the wrong rule
                m_plainKey = plainKey;
            }
            m_afterWhole = false;
            return ComposeStale(m_current);
        }
        // The first change of a photo whose tiles were given back: the file stays on screen, and every tile takes its place as it comes.
        if (fromFile && work && !whole && !work->first && m_patchesDue == 0 && o.colorFix != ColorFix::AdaIN && (colors.empty() || colors == L",c") &&
            m_afterSignature == m_afterBase + operationsNow)
        {
            AfterIsWhole(false);
            for (int32_t i = 0; i < work->job->Grid().tile_count; ++i) m_afterStale.insert(i);
            m_afterStep = {};
            m_afterStats = std::make_shared<ColorStats>();
            m_afterStatsTiles = 0;
            GiveBack(std::exchange(m_afterPlain, nullptr));
            m_plainKey.clear();
            m_sharpKey = std::to_wstring(sharpen) + L"," + std::to_wstring(int(o.sharpenMethod));
            m_afterPart = 0;
            m_afterSignature = signature;
            m_afterLooks = looks;
            m_afterPlace = place;
            m_afterBase = base;
            m_afterJobId = jobId;
            m_afterWhole = false;
            return ComposeStale(m_current);
        }
        if (keep && m_after && ((work->overlayPending && colors.empty()) || // another adapter: grey in between would only flicker
                                PassOf(m_current)))                         // an adapter's pass is to come, a fraction of a second
        {
            m_afterWhole = false; // what is composed until then is with the new settings already
            return;
        }
        // The side shown is kept, and one of the settings as they are now is there again at once. (Asked first: short of memory, keeping it gives
        // up colours too, these among them.)
        ColorPart const* const shownPart = colors.starts_with(L",l") ? ShownPart(m_current, *work) : nullptr;
        uint64_t const part = shownPart ? shownPart->id : 0;
        KeepSide();
        if (work && TakeSide(signature, place, base, *work))
        {
            m_afterLooks = looks;
            return;
        }
        m_afterWhole = false; // until it is made
        // Only Restore colors, Skin tones or Sharpen changed: the side before them is still good, and recoloured at once.
        bool const recolor = keep && m_afterPlain && !m_plainKey.empty() && plainKey == m_plainKey;
        // A kept side's is not written over, and one of another touch-up is not recolored where a tile is missing.
        if ((plainKey.empty() || plainKey != m_plainKey) && (m_afterPlain.use_count() > 1 || jobId != m_afterJobId)) GiveBack(std::exchange(m_afterPlain, nullptr));
        bool const recolors = o.colorRestore != ColorRestoreMode::Never || (skin.map && skin.correction.state != SRUP_SKIN_NONE);
        m_plainKey = recolors ? plainKey : std::wstring(); // what the patches from now on keep
        std::wstring const sharpKey = std::to_wstring(sharpen) + L"," + std::to_wstring(int(o.sharpenMethod));
        bool const colorsOnly = recolor && sharpKey == m_sharpKey;
        m_sharpKey = sharpKey;
        // (It is not sharpened. For another look or other colors that will do until the tiles follow; for a slider that leaves these alone the picture would go soft for a moment.)
        bool const soft = recolor && sharpen > 0 && looks == m_afterLooks && !work->job->IsPlanned();
        m_afterLooks = looks;
        m_afterPart = part;
        m_afterSignature = signature;
        m_afterPlace = place;
        m_afterBase = base;
        m_afterJobId = jobId;
        // An adapter's colours before they are finished: recoloured at once and no more, for its tiles come next.
        if (colorsOnly && sharpen <= 0 && m_patchesDue == 0 && !colors.empty() && colors != L",c")
        {
            ++*m_afterGeneration; // the recolouring before it stops
            PostRecolor(true);
            m_afterWhole = canKeep();
            if (m_afterWhole) m_afterJob = work->job;
            return;
        }
        ResyncAfter(keep || whole, recolor && !soft);
    }

    void MainWindow::ResyncAfter(bool keepShown, bool recolor)
    {
        ++*m_afterGeneration;
        if (m_composer) m_composer->Clear();
        m_patchesDue = 0;
        m_recolor.Stops();
        m_afterStats = std::make_shared<ColorStats>();
        m_afterStatsTiles = 0;
        AfterIsWhole(false);
        if (!keepShown || !m_after)
        {
            auto old = std::exchange(m_after, nullptr);
            auto oldPlain = std::exchange(m_afterPlain, nullptr);
            m_afterSettled = 0;
            m_redrawnShown = nullptr;
            m_touchShow.AfterIs({}, {});
            if (m_renderer) m_renderer->SetAfter(nullptr);
            GiveBack(std::move(old));
            GiveBack(std::move(oldPlain));
            RequestRender();
        }
        if (!m_image || !HasImage(m_view)) return;
        QueueItem const* item = m_queue.Find(m_current);
        if (!item) return;
        auto it = m_work.find(m_current);
        if (it != m_work.end() && JobWaits(it->second)) // its tiles, if it has any, are of another touch-up
        {
            m_afterSignature.clear(); // nothing of it is on screen, also when it is the photo's again without a new job
            return;
        }
        if (it != m_work.end() && it->second.job && it->second.key == JobKey())
        {
            if (recolor) PostRecolor(it->second.job->IsPlanned()); // no patches follow for that one
            // Every tile present, nearest the middle of the view first, several at once.
            double const z = m_view.zoom * m_shownReduction;
            auto const middle = [&](double at, int32_t size) { return z > 0 ? int32_t(std::clamp(at / z, 0.0, double(size - 1))) : size / 2; };
            auto const& job = it->second.job;
            srup_grid const& g = job->Grid();
            std::vector<int32_t> order(size_t(g.tile_count));
            Ctx().engine.srup_grid_order_nearest(&g, middle(m_view.viewW / 2 - m_view.ox, g.output_width), middle(m_view.viewH / 2 - m_view.oy, g.output_height), order.data(),
                                                 g.tile_count);
            std::vector<srup_rect> changed;
            for (int32_t index : order)
            {
                if (!job->TileDone(index)) continue;
                srup_tile_info info{};
                info.size = sizeof(info);
                Ctx().engine.srup_grid_tile(&g, index, 0, &info);
                changed.push_back(info.visible);
            }
            m_afterStatsTiles = int32_t(changed.size());
            AfterIsWhole(m_afterStatsTiles == g.tile_count);
            if (job->IsPlanned()) m_afterJobId = 0; // what stays on screen has other operations: its second pass is no step from it (StepAfter)
            m_afterAgainTiles = m_afterStatsTiles;
            m_redrawnShown = it->second.first ? nullptr : it->second.redrawn;
            ComposeAfter(m_current, std::move(changed), keepShown); // what stays, stays where a tile is still missing
            return;
        }
        if (TouchStatePtr saved; SavedShows(*item, &saved)) ShowSavedResult(m_current, item->outputPath, saved);
    }

    // AdaIN's statistics are measured at the first tile composed and kept while tiles arrive, so that every tile gets
    // the same correction. Once no more are coming (a preview's end) they are measured over all that are present.
    void MainWindow::RefreshAfterStats()
    {
        if (m_closing || OptionsFor(m_current).colorFix != ColorFix::AdaIN) return;
        auto it = m_work.find(m_current);
        if (it == m_work.end() || !it->second.job || it->second.key != JobKey() || LayerComes(it->second)) return;
        if (it->second.job->TilesDone() != m_afterStatsTiles) ResyncAfter(true);
    }

    // The patches composed as the tiles finished have AdaIN's statistics of the tiles there by then, and Flash's colour
    // correction only where the tiles around them were there too, as a painted photo's colours are held, and those laid on by hand:
    // with every tile, the picture is composed once more, so that it is the saved result.
    void MainWindow::ResyncComplete(uint64_t id)
    {
        auto it = m_work.find(id);
        if (id != m_current || it == m_work.end() || !it->second.job || it->second.key != JobKey() || JobWaits(it->second) || LayerComes(it->second)) return;
        srup_grid const& g = it->second.job->Grid();
        if (g.tile_count > 1 && it->second.job->TilesDone() == g.tile_count && !m_afterTogether && ComposedTogether(id)) return ResyncAfter(true);
        ComposeStale(id, true); // a part of it, after a stroke or where only a part has tiles
    }

    // Everything on screen is composed anew, or was: with every tile there?
    void MainWindow::AfterIsWhole(bool whole)
    {
        m_afterStale.clear();
        m_afterAgain.clear();
        m_afterAgainTiles = 0;
        m_afterTogether = whole;
    }

    // `to` takes the place of `from` for another touch-up. `shown`: the job of the tiles on screen (of 16x it is not always `from`), `same`: the tiles
    // that `to` has from it. A tile can be the same and its colors not: they are held at the hints that are there now.
    void MainWindow::StepAfter(EngineJob const& from, EngineJob const& shown, EngineJob const& to, std::vector<int32_t> const& same)
    {
        m_afterStep = {};
        srup_grid const &g = to.Grid(), &before = shown.Grid();
        if (before.tile_count != g.tile_count || before.tiling != g.tiling || before.output_width != g.output_width || before.output_height != g.output_height) return;
        m_afterStep = {from.Id(), to.Id(), {}};
        if (to.IsPlanned()) return;
        std::set<int32_t> const kept(same.begin(), same.end());
        TouchHints const *const old = shown.Hints().get(), *const now = to.Hints().get();
        std::vector<PixelRect> const hints = HintsApart(old, now);
        PixelSize const input = now ? now->Input() : old ? old->Input() : PixelSize{1, 1};
        for (int32_t i = 0; i < g.tile_count; ++i)
        {
            srup_tile_info info{};
            info.size = sizeof(info);
            if (kept.count(i) && Ctx().engine.srup_grid_tile(&g, i, 0, &info) == SRUP_OK)
            {
                srup_rect const& t = info.visible;
                double const sx = double(g.output_width) / input.w, sy = double(g.output_height) / input.h;
                if (std::none_of(hints.begin(), hints.end(), [&](PixelRect const& h) {
                        return h.x * sx < t.x + t.width && t.x < (h.x + h.w) * sx && h.y * sy < t.y + t.height && t.y < (h.y + h.h) * sy;
                    }))
                    continue;
            }
            m_afterStep.changed.push_back(i);
        }
    }

    // What a stroke has changed on screen: its tiles, as far as they are there, and as much around them as a step after the tiles reaches
    // from them. The others look as they did. `last`: no more tiles are coming for now, so those composed while one was missing get what they lack.
    void MainWindow::ComposeStale(uint64_t id, bool last)
    {
        auto const it = m_work.find(id);
        if (id != m_current || it == m_work.end() || !it->second.job || it->second.key != JobKey() || JobWaits(it->second) || LayerComes(it->second)) return;
        auto const& job = it->second.job;
        srup_grid const& g = job->Grid();
        if (last && std::exchange(m_afterAgainTiles, job->TilesDone()) != job->TilesDone())
        {
            m_afterStale.insert(m_afterAgain.begin(), m_afterAgain.end());
            m_afterAgain.clear();
        }
        if (m_afterStale.empty()) return;
        // The hold on the hints 84 pixels, Flash's color correction and the one of Color fix 31 each, the seams' detail 20, Sharpen the rest; the
        // hold on a signal's colors 2.5 sigma (srup.h).
        int32_t const reach = 200 + job->HoldReach();
        auto const around = [&](int32_t i, int32_t by) {
            srup_tile_info info{};
            info.size = sizeof(info);
            if (Ctx().engine.srup_grid_tile(&g, i, 0, &info) != SRUP_OK) return srup_rect{};
            srup_rect const& t = info.visible;
            int32_t const x0 = std::max(0, t.x - by), y0 = std::max(0, t.y - by);
            return srup_rect{x0, y0, std::min(g.output_width, t.x + t.width + by) - x0, std::min(g.output_height, t.y + t.height + by) - y0};
        };
        constexpr int32_t kPiece = 1024;
        ModelFile const* const model = SelectedModel();
        // Flash's color correction is left out of all of a piece that a missing tile has a part in.
        int32_t const further = model && model->info.variant == SRUP_VARIANT_FLASH ? kPiece : 0;
        std::vector<srup_rect> missing; // and as far as they have a part in what is around them
        for (int32_t i = 0; ComposedTogether(id) && i < g.tile_count; ++i)
            if (!job->TileDone(i)) missing.push_back(around(i, reach + further));
        std::vector<srup_rect> tiles, rings, redrawn; // redrawn: the places that waited for one of these tiles
        std::erase_if(m_afterStale, [&](int32_t i) {
            if (!job->TileDone(i)) return false;
            srup_rect const ring = around(i, reach);
            tiles.push_back(around(i, 0));
            rings.push_back(ring);
            if (it->second.redrawn && !it->second.first)
                for (srup_rect const& r : it->second.redrawn->ReadyWith(*job, i))
                    if (std::none_of(redrawn.begin(), redrawn.end(), [&](srup_rect const& o) { return o.x == r.x && o.y == r.y && o.width == r.width && o.height == r.height; }))
                        redrawn.push_back(r);
            if (std::any_of(missing.begin(), missing.end(), [&](srup_rect const& m) {
                    return m.x < ring.x + ring.width && ring.x < m.x + m.width && m.y < ring.y + ring.height && ring.y < m.y + m.height;
                }))
            {
                m_afterAgain.insert(i);
                if (!last) m_afterAgainTiles = 0;
            }
            return true;
        });
        if (m_afterStale.empty() && m_afterAgain.empty() && m_afterTogether) m_afterStatsTiles = job->TilesDone();
        if (tiles.empty()) return;
        std::vector<srup_rect> changed = Apart(tiles, rings, kPiece);
        changed.insert(changed.end(), redrawn.begin(), redrawn.end());
        ComposeAfter(id, std::move(changed), true); // the tile that is still missing beside them keeps its old picture
    }

    bool MainWindow::ComposedTogether(uint64_t id)
    {
        ModelFile const* model = SelectedModel();
        auto const it = m_work.find(id);
        return OptionsFor(id).colorFix == ColorFix::AdaIN || (model && model->info.variant == SRUP_VARIANT_FLASH) ||
               (it != m_work.end() && (Painted(it->second) || (it->second.job && it->second.job->Hints())));
    }

    // The instant answer to a change of the colour settings: Restore colors applied to m_afterPlain at the size shown, over
    // the part in view (all of it when that is small: a few milliseconds), without Sharpen; the exact patches
    // follow on the same compositor thread, so they always land after it. `all`: none follow, and the rest of the picture
    // is recoloured too.
    void MainWindow::PostRecolor(bool all)
    {
        if (!m_afterPlain) return;
        HostImage const& plain = *m_afterPlain;
        uint32_t x0 = 0, y0 = 0, x1 = plain.w, y1 = plain.h;
        if (uint64_t(plain.w) * plain.h > 4'000'000 && m_view.zoom > 0)
        {
            auto clampTo = [](double v, uint32_t hi) { return uint32_t(std::clamp(v, 0.0, double(hi))); };
            x0 = clampTo(std::floor(-m_view.ox / m_view.zoom), plain.w);
            y0 = clampTo(std::floor(-m_view.oy / m_view.zoom), plain.h);
            x1 = clampTo(std::ceil((m_view.viewW - m_view.ox) / m_view.zoom), plain.w);
            y1 = clampTo(std::ceil((m_view.viewH - m_view.oy) / m_view.zoom), plain.h);
            if (all) RecolorPart(x0, y0, x1, y1);
            if (all) return RecolorRows(m_recolor.Begin(), 0);
        }
        if (!all) return RecolorPart(x0, y0, x1, y1);
        RecolorPart(x0, y0, x1, y1, [this, run = m_recolor.Begin()] { m_recolor.Ends(run); });
    }

    void MainWindow::RecolorRows(uint64_t run, uint32_t y0)
    {
        if (!m_recolor.Goes(run, m_patchesDue != 0)) return;
        if (!m_afterPlain || y0 >= m_afterPlain->h)
        {
            if (!m_afterPlain) m_afterSignature.clear(); // the rest has the colors before
            return m_recolor.Ends(run);
        }
        uint32_t const y1 = std::min(m_afterPlain->h, y0 + std::max(64u, 4'000'000u / std::max(1u, m_afterPlain->w)));
        RecolorPart(0, y0, m_afterPlain->w, y1, [this, run, y1] { RecolorRows(run, y1); });
    }

    // One part of the "after" side at the size shown; `then` runs once it is on screen, unless something replaced it.
    void MainWindow::RecolorPart(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, std::function<void()> then)
    {
        if (!m_composer || !m_afterPlain || !m_after || x1 <= x0 || y1 <= y0) return;
        HostImage const& plain = *m_afterPlain;
        if (plain.w != m_after->Width() || plain.h != m_after->Height() || x1 > plain.w || y1 > plain.h) return;
        auto patch = std::make_shared<AfterPatch>();
        patch->x = x0;
        patch->y = y0;
        patch->w = x1 - x0;
        patch->h = y1 - y0;
        patch->over = true; // the picture before m_afterPlain's stays where a tile is still missing
        ColorStep const color = PostFor(m_current).color;
        uint64_t const generation = m_afterGeneration->load();
        uint32_t const plainW = plain.w, plainH = plain.h;
        // (weak: whether anything but a kept side has the pixels is asked elsewhere)
        auto recolor = [weak = get_weak(), dispatcher = DispatcherQueue(), patch, source = std::weak_ptr<HostImage const>(m_afterPlain), lock = m_plainLock, color,
                          generation, current = m_afterGeneration, plainW, plainH, then = std::move(then), under = AskForNext()]() mutable {
            if (current->load() != generation) return;
            std::vector<uint8_t> pixels(size_t(patch->w) * patch->h * 4);
            if (auto const plain = source.lock())
            {
                constexpr uint32_t kRows = 32; // so short is the wait of a tile that comes meanwhile (OnAfterPatch)
                for (uint32_t y = 0; y < patch->h; y += kRows)
                {
                    std::lock_guard guard(*lock);
                    for (uint32_t r = y; r < std::min(patch->h, y + kRows); ++r)
                        std::memcpy(pixels.data() + size_t(r) * patch->w * 4, plain->Row(patch->y + r) + size_t(patch->x) * 4, size_t(patch->w) * 4);
                }
            }
            else throw std::bad_alloc(); // the picture is another by now: this one is never finished
            RecolorPlain(color, pixels.data(), size_t(patch->w) * 4, int32_t(plainW), int32_t(plainH), *patch);
            if (current->load() != generation) return;
            patch->next = WithPatch(nullptr, *patch, plainW, plainH);
            patch->whole = patch->next != nullptr;
            if (!patch->whole && under)
            {
                patch->next = WithPatch(under.get(), *patch, plainW, plainH);
                patch->nextFor = std::exchange(under, nullptr);
            }
            patch->laid = patch->next != nullptr;
            if (current->load() != generation) return;
            dispatcher.TryEnqueue([weak, patch = std::move(patch), generation, then = std::move(then)]() mutable {
                auto self = weak.get();
                if (self) self->OnAfterPatch(generation, std::move(patch), std::move(then));
            });
        };
        m_composer->Post([weak = get_weak(), dispatcher = DispatcherQueue(), generation, recolor = std::move(recolor)]() mutable {
            try
            {
                recolor();
            }
            catch (std::bad_alloc const&) // leaving the thread it would end the program
            {
                dispatcher.TryEnqueue([weak, generation] { // no patches follow: what is on screen is not of these settings, and is not kept as theirs
                    auto const self = weak.get();
                    if (!self || generation != self->m_afterGeneration->load()) return;
                    if (self->m_patchesDue == 0) self->m_afterSignature.clear();
                    self->m_recolor.Fails(self->m_patchesDue != 0);
                });
            }
        });
    }

    // A finished file whose tiles were given back is shown from its saved PNG. `saved`: its touch-up, which the viewer has to know, to lay what was
    // changed since over the picture.
    void MainWindow::ShowSavedResult(uint64_t id, std::wstring const& path, TouchStatePtr saved)
    {
        uint64_t const generation = m_afterGeneration->load();
        uint32_t const w = uint32_t(m_view.imageW), h = uint32_t(m_view.imageH);
        bool const strokes = saved && saved->key.local && m_image && m_imageId == id;
        // The model's colors in it; not kept any more: the strokes as they are, and what is taken back then goes from the picture with its new tiles.
        auto const known = m_touchResults.find(id);
        Engine::Fields const answer = !strokes ? nullptr : known != m_touchResults.end() && SameTouch(known->second.saved, saved) && known->second.answer ? known->second.answer : StrokeAnswer(id, saved);
        bool const sliders = saved && !(saved->touch.tones == ToneSliders{}) && m_image && m_imageId == id;
        bool const inside = strokes && !answer && (known != m_touchResults.end() && SameTouch(known->second.saved, saved) ? known->second.inside : LinesBy(id) != nullptr);
        bool const reduced = m_shownReduction < 1;
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, std::wstring path, uint64_t id, uint64_t generation,
           std::shared_ptr<std::atomic<uint64_t>> current, uint32_t w, uint32_t h, TouchStatePtr saved, bool strokes, TouchPlace place,
           LayersWish layers, Engine::Fields answer, LightOf light, bool laid, bool inside, bool reduced) -> fire_and_forget {
            co_await resume_background();
            auto cancelled = [current, generation] { return current->load() != generation; };
            auto pyramid = std::make_shared<ImagePyramid>();
            pyramid->levels.emplace_back();
            if (DecodeImage(path, cancelled, pyramid->levels[0]) != DecodeResult::Ok) co_return;
            // Shown reduced: the level that matches the displayed size; otherwise it must be the displayed size.
            // Auto (training buckets): the result is the bucket, which the display matches within a few per cent; it
            // is brought to the displayed size exactly (a larger result is still reduced by levels below).
            // A result resized back to the original's size is brought to the displayed size, that of the upscale, too.
            if (HostImage& l0 = pyramid->levels[0]; (l0.w != w || l0.h != h) && w > 0 && h > 0 && (!reduced || l0.w * 10 <= w * 11))
            {
                std::vector<uint8_t> px;
                try
                {
                    px = ResampleBox8(l0.px.get(), int32_t(l0.w), int32_t(l0.h), l0.stride, 4, {0, 0, int32_t(l0.w), int32_t(l0.h)}, int32_t(w), int32_t(h));
                }
                catch (std::bad_alloc const&) // up to the size of the whole upscale: without the memory, the side stays empty
                {
                    co_return;
                }
                HostImage fitted;
                if (!fitted.Allocate(w, h)) co_return;
                for (uint32_t y = 0; y < h; ++y) std::memcpy(fitted.Row(y), px.data() + size_t(y) * w * 4, size_t(w) * 4);
                l0 = std::move(fitted);
            }
            if (!BuildPyramid(*pyramid, 512, cancelled)) co_return;
            while (!pyramid->levels.empty() && pyramid->levels[0].w > w + 1) pyramid->levels.erase(pyramid->levels.begin());
            if (pyramid->levels.empty()) co_return;
            TouchMade made;
            made.laid = laid;
            if (inside) made.inside = TouchPaint(saved, &saved->touch.actions);
            try
            {
                if (strokes)
                {
                    made.drawn = WaitFor(layers.drawn, cancelled);
                    layers = {};
                    if (cancelled()) co_return;
                    if (!(made.drawn.Place() == place))
                        made.drawn = StrokeLayers().Set(inside ? StrokesOnGrey(saved->touch.actions, place.photo, cancelled) : saved->touch.actions, place, answer != nullptr, answer, cancelled).result;
                }
                if (light.light && !(made.sliders = light.Position(Ctx().engine, saved->touch.tones))) co_return;
            }
            catch (std::bad_alloc const&) // then it is not shown from the file
            {
                co_return;
            }
            dispatcher.TryEnqueue([=] {
                auto self = weak.get();
                if (!self || self->m_afterGeneration->load() != generation || self->m_current != id || !self->m_renderer) return;
                self->m_after = pyramid;
                self->m_touchShow.AfterIs(made, {pyramid->Width(), pyramid->Height()});
                self->m_renderer->SetAfter(pyramid);
                self->ShowLaid();
                self->RequestRender();
            });
        }(get_weak(), DispatcherQueue(), path, id, generation, m_afterGeneration, w, h, saved, strokes, strokes ? InputPlace() : TouchPlace{},
          strokes ? LayersFor(id, saved, answer) : LayersWish{}, answer, sliders ? ShownLight() : LightOf{}, PainterIn(OptionsFor(id)) != nullptr, inside, reduced);
    }

    // Composes the part of the "after" side that `changed` (output pixels) affects, on the compositor thread.
    void MainWindow::ComposeAfter(uint64_t id, srup_rect changed) { ComposeAfter(id, std::vector<srup_rect>{changed}); }

    // Several areas in one task of the compositor thread, up to the thread count of them at once (each patch's
    // operations keep their own threads: measured faster than one thread per patch). The task as a whole keeps its
    // place in the order: a tile that finishes later is composed after it, so an older patch never lands over a
    // newer one.
    // `over`: where no tile is there yet, what is on screen stays.
    void MainWindow::ComposeAfter(uint64_t id, std::vector<srup_rect> changed, bool over)
    {
        if (!m_composer || !m_renderer || m_closing || id != m_current || changed.empty()) return;
        auto it = m_work.find(id);
        if (it == m_work.end() || !it->second.job || it->second.key != JobKey() || JobWaits(it->second)) return;
        // A job that has just been made, or a preview's first tile. (Not SyncAfter: "after" has not settled, what is to be composed here is not
        // counted yet.)
        DrawLayers();
        SyncAfterTiles();
        PostOptions post = PostFor(id);
        uint64_t const generation = m_afterGeneration->load();
        double const reduction = m_shownReduction;
        int32_t const threads = Ctx().settings.threadCount;
        bool const withPlain = !m_plainKey.empty(); // kept for PostRecolor while there are colours to change
        m_patchesDue += int64_t(changed.size());
        uint32_t const w = uint32_t(m_view.imageW), h = uint32_t(m_view.imageH);
        bool const first = !m_after && m_nextAsked != generation, firstPlain = withPlain && !m_afterPlain && m_nextAsked != generation;
        auto under = AskForNext();
        m_nextAsked = generation;
        m_composer->Post([weak = get_weak(), dispatcher = DispatcherQueue(), id, job = it->second.job, changed = std::move(changed), post, reduction, generation,
                          current = m_afterGeneration, stats = m_afterStats, threads, withPlain, over, touched = MadeOf(it->second), under = std::move(under), w, h, first,
                          firstPlain, inside = m_plainKey.ends_with(L"|s")]() mutable {
            if (current->load() != generation) return;
            // What the patches lie on, where it is not there yet: whichever comes first brings it along.
            std::shared_ptr<ImagePyramid> ground = under ? CopyOfPyramid(*under) : first ? std::make_shared<ImagePyramid>() : nullptr;
            if (first && !AllocatePyramid(*ground, w, h, 512)) ground = nullptr;
            std::shared_ptr<HostImage> nextPlain = firstPlain ? std::make_shared<HostImage>() : nullptr;
            if (nextPlain && !nextPlain->AllocateClear(w, h)) nextPlain = nullptr;
            std::weak_ptr<ImagePyramid const> const copied = std::exchange(under, nullptr);
            auto const failed = [&] {
                dispatcher.TryEnqueue([weak, generation] {
                    auto none = std::make_shared<AfterPatch>();
                    none->due = none->failed = true;
                    if (auto self = weak.get()) self->OnAfterPatch(generation, std::move(none));
                });
            };
            if (post.colorFix == ColorFix::AdaIN)
            {
                try
                {
                    if (!stats->valid) *stats = MeasureColorStats(*job); // the tiles present so far: approximate until complete
                    post.stats = *stats;
                }
                catch (std::bad_alloc const&) // leaving the thread it would end the program
                {
                    for (size_t i = 0; i < changed.size(); ++i) failed();
                    return;
                }
            }
            size_t const n = std::min(changed.size(), size_t(std::max(1, threads)));
            std::atomic<size_t> next{0};
            auto work = [&] {
                for (size_t i; (i = next.fetch_add(1)) < changed.size();)
                {
                    if (current->load() != generation) return;
                    try
                    {
                        auto patch = std::make_shared<AfterPatch>();
                        EngineError const e = ComposePatch(*job, changed[i], post, reduction, *patch, nullptr, withPlain);
                        bool const made = e.Ok();
                        if (e.soft && post.redrawn)
                            dispatcher.TryEnqueue([weak, id, of = post.redrawn->JobId(), generation] {
                                if (auto self = weak.get()) self->OnSoftNotLaid(id, of, generation);
                            });
                        if (!made) failed();
                        if (!made || current->load() != generation) continue;
                        patch->due = true;
                        patch->over = over;
                        patch->touched = touched;
                        patch->next = ground;
                        patch->nextFor = copied;
                        patch->nextPlain = nextPlain;
                        patch->strengthInside = inside;
                        dispatcher.TryEnqueue([weak, patch = std::move(patch), generation]() mutable {
                            if (auto self = weak.get()) self->OnAfterPatch(generation, std::move(patch));
                        });
                    }
                    catch (...) // no memory for this area, like one that failed: leaving the thread it would end the program
                    {
                        try
                        {
                            failed();
                        }
                        catch (...)
                        {
                        }
                    }
                }
            };
            std::vector<std::thread> helpers;
            try
            {
                helpers.reserve(n);
                for (size_t t = 1; t < n; ++t) helpers.emplace_back(work);
            }
            catch (std::exception const&) // no more threads, or no memory for them: those there are do it
            {
            }
            work();
            for (auto& t : helpers) t.join();
        });
    }

    bool MainWindow::AfterKept() const
    {
        return m_after && std::any_of(m_sides.begin(), m_sides.end(), [&](AfterSide const& s) { return s.after == m_after; });
    }

    // Once in a generation: a kept side is copied by the first task that needs it.
    std::shared_ptr<ImagePyramid const> MainWindow::AskForNext()
    {
        uint64_t const generation = m_afterGeneration->load();
        if (m_nextAsked == generation || !AfterKept()) return nullptr;
        m_nextAsked = generation;
        return m_after;
    }

    void MainWindow::TakeAfter(std::shared_ptr<ImagePyramid> next)
    {
        auto old = std::exchange(m_after, std::move(next));
        m_renderer->ReplaceAfter(m_after);
        GiveBack(std::move(old));
    }

    fire_and_forget MainWindow::GiveBack(std::shared_ptr<void const> picture)
    {
        if (!picture) co_return;
        co_await resume_background();
        picture = nullptr;
    }

    void MainWindow::OnAfterPatch(uint64_t generation, std::shared_ptr<AfterPatch> patch, std::function<void()> then)
    {
        m_partsToLay.push_back({generation, std::move(patch), std::move(then)});
        LayParts();
    }

    void MainWindow::LayParts()
    {
        while (!m_laying && !m_partsToLay.empty())
        {
            PartToLay& next = m_partsToLay.front();
            if (!m_renderer || m_closing || next.generation != m_afterGeneration->load())
            {
                GiveBack(std::move(next.patch));
                m_partsToLay.pop_front();
                continue;
            }
            // Not into what is on screen while a slider moves: the tiles there would show the position before until it is laid. (RenderViewer goes on with it.)
            if (m_after && !AfterKept() && PhotoMoves()) return;
            AfterPatch const& patch = *next.patch;
            // (a late one may come from before that changed)
            bool const withPlain = !patch.plain.empty() && patch.strengthInside == m_plainKey.ends_with(L"|s");
            Laying of{next.patch, m_after, AfterKept(), uint32_t(m_view.imageW), uint32_t(m_view.imageH), withPlain && m_after ? m_afterPlain : nullptr, withPlain, m_plainLock};
            auto lay = [weak = get_weak(), dispatcher = DispatcherQueue(), of = std::move(of)]() mutable {
                Laid laid = Lay(of);
                auto both = std::make_shared<std::pair<Laying, Laid>>(std::move(of), std::move(laid));
                dispatcher.TryEnqueue([weak, both = std::move(both)]() mutable {
                    if (auto self = weak.get()) self->PartLaid(both->first, both->second);
                    GiveBack(std::move(both)); // they may be the last to have a large picture
                });
            };
            m_laying = true;
            if (m_after && !AfterKept()) m_renderer->Laying({int32_t(patch.x), int32_t(patch.y), int32_t(patch.w), int32_t(patch.h)}); // into what is on screen
            if (!m_partLayer.Add({lay})) lay(); // no thread is to be had
        }
    }

    void MainWindow::PartLaid(Laying const& of, Laid const& laid)
    {
        Frames().Counts(FrameTimes::What::Laid);
        FrameTimes::Scope const laying(Frames(), FrameTimes::Kind::Lay);
        m_laying = false;
        if (m_renderer)
        {
            m_renderer->Laying({});
            RequestRender(); // for what has waited, whatever becomes of the part
        }
        if (m_partsToLay.empty()) return;
        PartToLay part = std::move(m_partsToLay.front());
        m_partsToLay.pop_front();
        if (!m_renderer || m_closing) return;
        bool const wanted = part.generation == m_afterGeneration->load();
        if (laid.noCopy && wanted && m_after == of.on) // the version gives its picture up
        {
            std::erase_if(m_sides, [&](AfterSide const& s) { return s.after == m_after; });
            m_partsToLay.push_front(std::move(part));
            return LayParts();
        }
        AfterPatch const& patch = *part.patch;
        // (Not wanted any more, it is in the picture all the same, if that is still the one on screen.)
        if (laid.fine && patch.w && patch.h && m_after == of.on && (wanted || laid.picture == of.on))
        {
            if (!m_after)
            {
                m_after = laid.picture;
                m_afterPlain = nullptr;
                m_touchShow.AfterIs({}, {m_after->Width(), m_after->Height()});
                m_renderer->SetAfter(m_after);
            }
            else if (laid.picture != m_after) TakeAfter(laid.picture);
            if (!patch.tiles.empty()) // (without any it is recolored from pixels that were there)
            {
                m_touchShow.AfterGot(patch.tiles, patch.touched);
                m_afterSettled = 0;
            }
            if (of.withPlain && m_afterPlain == of.plain && patch.strengthInside == m_plainKey.ends_with(L"|s")) m_afterPlain = laid.plain;
            m_renderer->InvalidateAfter(patch.x, patch.y, patch.x + patch.w, patch.y + patch.h, true);
            RequestRender();
        }
        if (wanted)
        {
            if (patch.due) --m_patchesDue; // however it ended: a count that stays above 0 would hold up all that waits for it
            if (!laid.fine) m_afterSignature.clear(); // what is on screen is not of these settings, and is not kept as theirs
            RequestRender();
            if (patch.due && m_patchesDue == 0) TouchNote("the tiles there are on screen");
            if (m_recolor.Begins(m_patchesDue != 0)) PostRecolor(true);
            if (!m_afterSignature.empty()) AfterSettles();
            if (m_patchesDue == 0) ShowLaid();
            if (part.then) part.then();
        }
        GiveBack(std::move(part.patch));
        LayParts();
        AdjustSettles();
    }

    // Operations changed (Fidelity, Color fix, Sharpen, Restore colors): reapplied at once to the tiles held, with no GPU pass;
    // for a slider, a moment after the last change so that a drag does not restart the work each step.
    void MainWindow::OnPostOptionsChanged(bool now)
    {
        NoteStep();
        if (now)
        {
            if (m_afterTimer) m_afterTimer.Stop();
            if (std::exchange(m_tonesMoved, false)) return OnJobOptionsChanged();
            SyncAfter();
            // The switch for small faces: of a photo without any there is no layer to come that would go on with the soft parts.
            if (SoftStandOf(m_current) == SoftStand::Due) RequestPreview();
            return;
        }
        if (!m_afterTimer)
        {
            m_afterTimer = DispatcherQueue().CreateTimer();
            m_afterTimer.Interval(std::chrono::milliseconds(250));
            m_afterTimer.IsRepeating(false);
            m_afterTimer.Tick([weak = get_weak()](auto const&, auto const&) {
                if (auto self = weak.get()) self->OnPostOptionsChanged(true);
            });
        }
        m_afterTimer.Stop();
        m_afterTimer.Start();
    }

    // Until then the old tiles stay on screen; they are of the photo healed as it was.
    void MainWindow::OnToneStrengthChanged()
    {
        m_tonesMoved = true;
        OnPostOptionsChanged();
    }

    // Scale, Creativity, Seed, pre-resize, Recover tones, the model or an engine choice changed: the tiles no longer apply.
    void MainWindow::OnJobOptionsChanged()
    {
        RenewTrueSize();
        DropStaleJobs();
        SyncAfter();
        UpdateSeedUsed();
        UpdateRunEstimate();
        UpdateUpscaleUi();
        RequestPreview();
        NoteStep();
    }

    // ---- tiles on demand (UI design 5.3) -----------------------------------------------------------------------

    // The tiles under the viewport are computed, nearest the click first: all of them, or as many as the memory has room for.
    // Asked a moment after the view settles, so a drag or a wheel turn does not ask at every step.
    void MainWindow::RequestPreview()
    {
        if (!m_closing) StartPreviewTimer(std::chrono::milliseconds(300));
    }

    void MainWindow::StartPreviewTimer(std::chrono::milliseconds wait)
    {
        if (!m_previewTimer)
        {
            m_previewTimer = DispatcherQueue().CreateTimer();
            m_previewTimer.IsRepeating(false);
            m_previewTimer.Tick([weak = get_weak()](auto const&, auto const&) {
                auto self = weak.get();
                if (!self) return;
                self->m_previewDue = false;
                self->UpdatePreview();
            });
        }
        m_previewTimer.Stop();
        m_previewTimer.Interval(wait);
        m_previewTimer.Start();
    }

    // As soon as the next frame is on screen: what is computed holds the card, and the frame would wait for it. Without a frame soon, all the same.
    void MainWindow::PreviewAfterFrame()
    {
        if (m_closing) return;
        StartPreviewTimer(std::chrono::milliseconds(100));
        m_previewAfterFrame = true;
        RequestRender();
    }

    void MainWindow::StopPreview(bool redraw)
    {
        m_previewAfterFrame = false;
        if (m_previewTimer) m_previewTimer.Stop();
        m_previewDue = false;
        if (m_previewRequest && m_engine) m_engine->Cancel(m_previewRequest);
        bool const ran = std::exchange(m_previewRequest, 0) != 0;
        if (m_previewOrder) m_previewOrder->Set({});
        m_previewOrder = nullptr;
        m_previewItem = 0;
        bool const drew = redraw && m_redrawRun && !RedrawWaited(m_redrawRun->item); // places for the preview; what is drawn of them stays
        if (drew) StopRedrawRun(0);
        if (ran || drew) UpdateRunEstimate(); // its progress goes
    }

    // Tiles are being made for the picture shown, or the job of the next ones: of the healed photo, or 16x's second pass.
    bool MainWindow::PreviewUnderWay() const
    {
        if (m_running || OtherRun()) return false;
        if (m_previewRequest) return m_previewItem == m_current;
        if (m_redrawRun && m_redrawRun->item == m_current) return true;
        if (m_previewDue) return true; // in a moment (PreviewPaused)
        auto const it = m_work.find(m_current);
        return m_previewHeld.empty() && !m_ejected && m_modelState == ModelState::Loaded && it != m_work.end() && (it->second.healing || it->second.second);
    }

    // Esc: the tiles made so far stay, and the others wait until the view or a setting is another.
    void MainWindow::HoldPreview()
    {
        m_previewHeld = PreviewView();
        StopPreview();
        RefreshAfterStats();
        if (!IsVideo(m_current)) RunStatusText().Text(Str(L"RunStatusCancelled")); // the line of a video says how its job stands
    }

    // What a preview is of: the picture, its settings and the part in view.
    std::wstring MainWindow::PreviewView() const
    {
        std::wstring k = std::to_wstring(m_current) + L"|" + JobKey();
        for (double const v : {m_view.zoom, m_view.ox, m_view.oy, m_view.viewW, m_view.viewH}) k += L"|" + std::to_wstring(v);
        return k;
    }

    void MainWindow::UpdatePreview()
    {
        ChainResult(m_current);
        // The tiles that another touch-up leaves as they are need no model: an earlier version that has come back gets them all the same.
        auto const heal = [this] {
            auto const it = m_work.find(m_current);
            if (it == m_work.end() || !it->second.job || it->second.key != JobKey()) return;
            ItemWork const& w = it->second;
            if (OnlyTouchWaits(w) && !w.healFailed) HealJob(m_current);
            // Nor does the second job of 16x, which has its tiles from the one before.
            else if (!JobWaits(w) && FirstWaits(w) && w.before && w.first->TilesDone() == w.first->Grid().tile_count && !w.second && !w.secondFailed && !RedrawLacks(m_current)) MakeSecond(m_current);
        };
        // Nor do the soft parts when no more than a stroke of theirs is gone, or was there before.
        auto const soften = [this] {
            auto const it = m_work.find(m_current);
            if (it == m_work.end() || !it->second.job || it->second.key != JobKey() || SoftStandOf(m_current, false) != SoftStand::Due) return;
            if (SoftWishText(*FirstJob(it->second), SoftWishOf(m_current, false)) != m_softNeedsModel && SyncRedraw(m_current) == RedrawNext::Soft) StartSoft(m_current);
        };
        // No preview during a run (UI design 4), after an Eject (3.2), or without a decoded file.
        if (PictureRun() || m_videoRunning || m_ejected || !m_engine || !m_image || !HasImage(m_view) || m_closing)
        {
            if (!PictureRun()) StopPreview();
            if (!PictureRun() && !m_videoRunning && !m_closing) heal(), soften();
            return;
        }
        if (m_slider.held && m_slider.moved) return StopPreview(); // asked again when it is let go (SliderHeld)
        if (m_modelState != ModelState::Loaded)
        {
            heal();
            soften();
            if (m_modelState == ModelState::Loading) LoadSelectedModel([this](bool ok) { if (ok) RequestPreview(); });
            return;
        }
        if (!m_previewHeld.empty())
        {
            if (m_previewHeld == PreviewView()) return;
            m_previewHeld.clear();
        }
        uint64_t const id = m_current;
        auto it = m_work.find(id);
        bool const haveJob = it != m_work.end() && it->second.job && it->second.key == JobKey();
        // Nothing to preview for a result shown on its own, or one whose saved file matches the settings.
        if (QueueItem const* item = m_queue.Find(id); !item || item->viewOnly || (!haveJob && item->state == ItemState::Saved && item->resultKey == JobKey()))
        {
            StopPreview();
            return;
        }
        if (!haveJob)
        {
            StopPreview(); // of another file, or of this one with other settings
            if (EarlierPasses(StillOptions(id)) > 0) return UpdateRunEstimate(); // several passes are the work of a run: no part of them can be had alone
            if (HoldsRented(id)) return; // a preview with other settings would take the place of a paid result that is not saved
            // The job first; preparing takes the decode and the pre-resize, off the UI thread.
            auto known = m_sizeById.find(id);
            if (known == m_sizeById.end() || known->second.w == 0) return;
            PrepareJob(id, [this, id](bool ok) {
                if (ok && id == m_current) UpdatePreview();
            });
            return;
        }
        m_previewLeftOut = 0;
        if (JobWaits(it->second))
        {
            // Recover tones: the pass and the job of the photo it heals come before any tile, under a second (OnJobHealed). The
            // colours to come are asked for meanwhile. Or the job is made again with the tiles the loaded model takes.
            StopPreview();
            EnsurePasses(id);
            EnsureOverlay(id);
            if (ItemWork const& w = it->second; InputsReady(id, w) && !w.healFailed) HealJob(id);
            return;
        }
        if (FirstWaits(it->second)) return PreviewFirst(id);
        std::vector<int32_t> wanted;
        TilesUnderView(&wanted);
        FreeUnseenWork();
        TilesForRedraw(id, wanted);
        TrimVersions(); // the earlier versions go before any of these is left out
        {
            EngineJob const& job = *it->second.job;
            size_t const room = RoomForPreview(job.Grid());
            size_t fit = 0, taken = 0;
            while (fit < wanted.size() && (taken += size_t(std::max(job.TilesFor(wanted[fit]), 1))) <= room) ++fit;
            if (fit < wanted.size()) m_previewLeftOut = int32_t(wanted.size() - fit), wanted.resize(fit);
        }
        if (wanted.empty())
        {
            StopPreview(false);
            RefreshAfterStats(); // a preview or a run that ended before its "done" could
            ResyncComplete(id);
            StepRedraw(id); // the places in view, once the upscale under them is there
            ColorShown();
            UpdateUpscaleUi(); // the last tile may have come from a run that had been stopped
            UpdateRunEstimate();
            return;
        }
        if (std::exchange(m_touchLineJob, 0) == it->second.job->Id()) m_touchLineChanged = int32_t(wanted.size()), m_touchLineView = PreviewView();
        if (PreviewPaused()) return UpdateRunEstimate();
        RunPreview(id, it->second.job, std::move(wanted));
    }

    // The tiles `wanted` of a job of the picture shown, in this order; a preview under way takes the new order.
    void MainWindow::RunPreview(uint64_t id, std::shared_ptr<EngineJob> const job, std::vector<int32_t> wanted)
    {
        if (m_previewItem == id && m_previewOrder && m_previewOrder->Set(wanted)) return UpdateRunEstimate(); // the running preview follows the view
        StopPreview();
        EnsurePasses(id); // both before the tiles: the engine takes its calls in order
        EnsureOverlay(id);
        m_previewItem = id;
        m_previewOrder = std::make_shared<TileOrder>();
        m_previewOrder->Set(wanted);
        m_lastTileAt = {};
        m_tilesSinceMark = 0;
        auto order = m_previewOrder;
        Engine::RunCallbacks callbacks;
        callbacks.tile = [this, id, order, of = job->Id()](srup_tile_result const& t) {
            OnRunTile(id, t, false, of);
            if (order == m_previewOrder) UpdateRunEstimate(); // not of one just stopped
        };
        if (OnePass(*job)) callbacks.started = [this] { m_lastTileAt = std::chrono::steady_clock::now(); };
        callbacks.done = [this, id, order](EngineError const& e) {
            if (order == m_previewOrder || !m_previewRequest) ResyncComplete(id); // also when stopped after its last tile
            if (order != m_previewOrder) return; // replaced or stopped
            m_previewRequest = 0;
            m_previewOrder = nullptr;
            m_previewItem = 0;
            if (id == m_current && TilesInstead(id, e)) return UpdatePreview();
            RefreshAfterStats();
            if (e.status == SRUP_E_DEVICE_OUT_OF_MEMORY)
                ShowMessage(StrF(L"MsgRunNoMemory", {FormatBytes(e.neededBytes), FormatBytes(e.freeBytes)}), InfoBarSeverity::Error);
            else if (e.status == SRUP_E_HOST_OUT_OF_MEMORY)
                ShowMessage(Str(L"MsgHostMemory"), InfoBarSeverity::Error);
            else if (!e.Ok() && !e.Cancelled() && !e.noModel)
                ShowMessage(StrF(L"MsgPreviewFailed", {std::wstring(to_hstring(e.message))}), InfoBarSeverity::Error);
            else if (e.Ok())
            {
                RefreshModelMemory();
                if (auto it = m_work.find(id); id == m_current && it != m_work.end() && it->second.job && (FirstWaits(it->second) || RedrawLacks(id))) UpdatePreview(); // 16x: now the second pass; or the places to be redrawn
                else ColorShown();
            }
            UpdateRunEstimate();
            UpdateUpscaleUi(); // Save as, when that was the last tile
        };
        m_previewRequest = m_engine->Run({job, {}, order, Ctx().settings.tilePipeline, TileAdapterFile(*job)}, std::move(callbacks));
        UpdateRunEstimate();
    }

    // The tiles of the current job that the viewport shows and that are not computed yet, nearest the focus point first;
    // returns how many tiles the viewport shows in all, `done` of them computed.
    int32_t MainWindow::TilesUnderView(std::vector<int32_t>* wanted, int32_t* done)
    {
        auto known = m_sizeById.find(m_current);
        if (known == m_sizeById.end() || known->second.w == 0 || !HasImage(m_view) || m_shownReduction <= 0) return 0;
        srup_grid g{};
        g.size = sizeof(g);
        if (!CurrentGrid(g)) return 0;
        // The visible part of the displayed image, in output pixels.
        double const z = m_view.zoom * m_shownReduction;
        double const x0 = std::max(0.0, -m_view.ox / z), y0 = std::max(0.0, -m_view.oy / z);
        double const x1 = std::min(double(g.output_width), (m_view.viewW - m_view.ox) / z), y1 = std::min(double(g.output_height), (m_view.viewH - m_view.oy) / z);
        if (x1 <= x0 || y1 <= y0) return 0;
        double fx = (x0 + x1) / 2, fy = (y0 + y1) / 2;
        if (m_previewFocusSet)
        {
            fx = std::clamp(m_previewFocusX, x0, x1);
            fy = std::clamp(m_previewFocusY, y0, y1);
        }
        std::vector<int32_t> order(size_t(g.tile_count));
        Ctx().engine.srup_grid_order_nearest(&g, int32_t(fx), int32_t(fy), order.data(), g.tile_count);
        auto it = m_work.find(m_current);
        EngineJob const* job = it != m_work.end() && it->second.job && it->second.key == JobKey() && !JobWaits(it->second) ? it->second.job.get() : nullptr;
        int32_t shown = 0;
        for (int32_t index : order)
        {
            srup_tile_info info{};
            info.size = sizeof(info);
            Ctx().engine.srup_grid_tile(&g, index, 0, &info);
            srup_rect const& v = info.visible;
            if (v.x >= x1 || v.x + v.width <= x0 || v.y >= y1 || v.y + v.height <= y0) continue;
            ++shown;
            bool const there = job && job->TileDone(index);
            if (there && done) ++*done;
            if (wanted && !there) wanted->push_back(index);
        }
        return shown;
    }
}
