#include "Settings.h"

#include "Gpus.h"
#include "OldColor.h"
#include "OutputSize.h"
#include "ResultNames.h"

#ifdef _WIN32
#include <windows.h>
#else
#include "common.h" // of the engine
#endif

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace srup_app
{
#ifdef _WIN32
    std::string ToUtf8(std::wstring_view w)
    {
        if (w.empty()) return {};
        int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
        std::string out(static_cast<size_t>(n), '\0');
        WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), out.data(), n, nullptr, nullptr);
        return out;
    }

    std::wstring FromUtf8(std::string_view s)
    {
        if (s.empty()) return {};
        int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
        std::wstring out(static_cast<size_t>(n), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
        return out;
    }
#else
    std::string ToUtf8(std::wstring_view w) { return srup::utf8_from_wide(std::wstring(w)); }
    std::wstring FromUtf8(std::string_view s) { return srup::wide_from_utf8(std::string(s)); }
#endif

    wchar_t const* OutputExtension(OutputFormat f)
    {
        return f == OutputFormat::Jpeg ? L".jpg" : f == OutputFormat::Webp ? L".webp" : L".png";
    }

    double SnapToStep(double v, double lo, double hi, double step)
    {
        if (!std::isfinite(v)) v = lo;
        v = std::clamp(v, lo, hi);
        double k = std::round((v - lo) / step);
        double r = lo + k * step;
        // Keep two decimals exact in text form (0.05 steps).
        r = std::round(r * 1000.0) / 1000.0;
        return std::clamp(r, lo, hi);
    }

    static constexpr char const* kColorInput[] = {"auto", "black_and_white", "as_is"};

    char const* ColorInputKey(ColorInput input) { return kColorInput[std::clamp(static_cast<int>(input), 0, 2)]; }

    ColorInput ColorInputFromKey(std::string_view key, ColorInput otherwise)
    {
        for (int i = 0; i < 3; ++i)
            if (key == kColorInput[i]) return static_cast<ColorInput>(i);
        return otherwise;
    }

    static constexpr char const* kSkinTones[] = {"off", "auto", "low", "medium", "high"};

    char const* SkinTonesKey(SkinTones level) { return kSkinTones[std::clamp(static_cast<int>(level), 0, 4)]; }

    SkinTones SkinTonesFromKey(std::string_view key, SkinTones otherwise)
    {
        for (int i = 0; i < 5; ++i)
            if (key == kSkinTones[i]) return static_cast<SkinTones>(i);
        return otherwise;
    }

    namespace
    {
        // Each once, and nothing that is no name.
        std::vector<std::string> QuestionNames(std::vector<std::string> const& from)
        {
            std::vector<std::string> names;
            for (std::string const& name : from)
            {
                bool const good = !name.empty() && name.size() <= 64 &&
                                  std::all_of(name.begin(), name.end(), [](char c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'; });
                if (good && std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
            }
            return names;
        }
    }

    bool Settings::Silenced(std::string_view question) const { return std::find(silenced.begin(), silenced.end(), question) != silenced.end(); }

    void Settings::Silence(std::string_view question)
    {
        if (!Silenced(question)) silenced.emplace_back(question);
    }

    UpscaleOptions SimpleOptions(UpscaleOptions o)
    {
        o.fidelity = 0;
        o.sharpen = 0;
        o.colorFix = ColorFix::None;
        o.colorRestore = ColorRestoreMode::Never;
        o.keepTint = 0;
        o.filmGrain = 0;
        o.skinTones = SkinTones::Off;
        o.smallFaces = false;
        o.redEye = false;
        o.tone = false;
        o.resize.mode = ResizeMode::None;
        return o;
    }

    void TakeSimpleOptions(UpscaleOptions& to, UpscaleOptions const& from)
    {
        to.scale = from.scale;
        to.twice = from.twice;
        to.evenBlur = from.evenBlur;
        to.creativity = from.creativity;
        to.output = from.output;
        to.scaleAuto = from.scaleAuto;
        to.trueSize = from.trueSize;
        to.seed = from.seed;
    }

    void Settings::Normalize()
    {
        if (theme != Theme::System && theme != Theme::Dark && theme != Theme::Light) theme = Theme::Dark;
        if (look != Look::Standard && look != Look::Ink) look = Look::Ink;
        if (static_cast<int>(accent) < 0 || static_cast<int>(accent) > 4) accent = Accent::Red;
        if (options.scale != 1 && options.scale != 2 && options.scale != 4) options.scale = 2;
        options.creativity = std::clamp(options.creativity, 0, 8);
        if (options.seed < -1) options.seed = -1;
        options.fidelity = showFidelity ? SnapToStep(options.fidelity, 0.0, 1.0, 0.05) : 0.0;
        options.sharpen = SnapToStep(options.sharpen, 0.0, 2.0, 0.05);
        if (static_cast<int>(options.sharpenMethod) < 0 || static_cast<int>(options.sharpenMethod) > 4)
            options.sharpenMethod = SharpenMethod::Bilateral;
        if (static_cast<int>(options.colorFix) < 0 || static_cast<int>(options.colorFix) > 2) options.colorFix = ColorFix::None;
        if (static_cast<int>(options.colorRestore) < 0 || static_cast<int>(options.colorRestore) > 2)
            options.colorRestore = ColorRestoreMode::Never;
        if (static_cast<int>(options.skinTones) < 0 || static_cast<int>(options.skinTones) > 4) options.skinTones = SkinTones::Auto;
        options.keepTint = SnapToStep(options.keepTint, 0.0, 1.0, 0.05);
        options.contrast = SnapToStep(options.contrast, 0.0, 1.0, 0.05);
        options.filmGrain = SnapToStep(options.filmGrain, 0.0, 1.0, 0.05);
        options.recolorStrength = std::clamp(options.recolorStrength, 0, 100);
        options.toneHighlights = SnapToStep(options.toneHighlights, 0.0, 1.5, 0.05);
        options.toneShadows = SnapToStep(options.toneShadows, 0.0, 1.5, 0.05);
        // A colour model's id is what the engine reads from its file (at most 63 characters): letters, digits, . _ -
        for (std::string* id : {&options.colorModel, &options.toneModel})
            if (id->size() > 63 || id->find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") != std::string::npos)
                id->clear();
        auto& r = options.resize;
        if (static_cast<int>(r.mode) < 0 || static_cast<int>(r.mode) > 7) r.mode = ResizeMode::None;
        if (r.mode == ResizeMode::TrueSize) r.mode = ResizeMode::None, options.trueSize = true;
        if (static_cast<int>(options.output.mode) < 0 || static_cast<int>(options.output.mode) > 6) options.output.mode = OutputMode::Upscaled;
        options.output.pixels = std::clamp(options.output.pixels, 16, 65536);
        options.output.area = std::clamp(options.output.area, 16, 65536);
        r.keep = r.keep > 0 ? std::clamp(r.keep, 1.0, 100.0) : 0.0;
        auto& bk = options.buckets;
        auto isTier = [](int32_t t) { return t == 2048 || t == 1536 || t == 1280 || t == 1024 || t == 768 || t == 512; };
        if (bk.trainer != Trainer::AiToolkit && bk.trainer != Trainer::Musubi) bk.trainer = Trainer::AiToolkit;
        if (!isTier(bk.resolution)) bk.resolution = 1024;
        if (bk.tooSmall != TooSmall::LowerTier && bk.tooSmall != TooSmall::X4ThenLowerTier) bk.tooSmall = TooSmall::LowerTier;
        if (!isTier(bk.minimumTier)) bk.minimumTier = 512;
        bk.minimumTier = std::min(bk.minimumTier, bk.resolution);
        if (bk.faithful != FaithfulSize::Reduced && bk.faithful != FaithfulSize::Full) bk.faithful = FaithfulSize::Reduced;
        bk.slider = std::clamp(bk.slider, 0, 2);
        bk.creativity = std::clamp(bk.creativity, 0, 8);
        if (static_cast<int>(r.fit) < 0 || static_cast<int>(r.fit) > 2) r.fit = FitMode::Proportional;
        if (static_cast<int>(r.condition) < 0 || static_cast<int>(r.condition) > 2) r.condition = ResizeCondition::OnlyIfLarger;
        r.width = std::clamp(r.width, 16, 65536);
        r.height = std::clamp(r.height, 16, 65536);
        filesInParallel = std::clamp(filesInParallel, 1, 8);
        if (outputLocation != OutputLocation::BesideImage && outputLocation != OutputLocation::Folder &&
            outputLocation != OutputLocation::TreeCopy)
            outputLocation = OutputLocation::BesideImage;
        if (static_cast<int>(outputFormat) < 0 || static_cast<int>(outputFormat) > 2) outputFormat = OutputFormat::Png;
        jpegQuality = std::clamp(jpegQuality, 1, 100);
        // The suffix is a file name part: no path separators or characters Windows refuses.
        suffix = CleanSuffix(suffix);
        auto& vd = video;
        if (vd.codec != VideoCodec::H264 && vd.codec != VideoCodec::H265) vd.codec = VideoCodec::H264;
        if (vd.h265BitDepth != 8 && vd.h265BitDepth != 10) vd.h265BitDepth = 10;
        if (static_cast<int>(vd.container) < 0 || static_cast<int>(vd.container) > 2) vd.container = VideoContainer::Automatic;
        if (static_cast<int>(vd.encoder) < 0 || static_cast<int>(vd.encoder) > 2) vd.encoder = VideoEncoder::Automatic;
        if (static_cast<int>(vd.quality) < 0 || static_cast<int>(vd.quality) > 3) vd.quality = VideoQuality::High;
        if (vaePrecision != VaePrecision::Fp16 && vaePrecision != VaePrecision::Bf16) vaePrecision = VaePrecision::Fp16;
        if (vd.afterInterrupted != AfterInterrupted::Ask && vd.afterInterrupted != AfterInterrupted::Leave)
            vd.afterInterrupted = AfterInterrupted::Ask;
        if (static_cast<int>(vd.mode) < 0 || static_cast<int>(vd.mode) > 3) vd.mode = VideoMode::FullHd;
        // H.265 needs the NVIDIA encoder: the Windows encoder makes H.264 only. The codec, the more visible choice, wins
        // over a contradicting encoder (a file edited by hand).
        if (vd.codec == VideoCodec::H265 && vd.encoder == VideoEncoder::Windows) vd.encoder = VideoEncoder::Automatic;
        overlap = SnapToStep(overlap, MinOverlap(tiling), 0.75, 0.05);
        earlierVersions = std::clamp(earlierVersions, 0, 20);
        threadCount = std::clamp(threadCount, 1, 64);
        gpus = NormalizeGpuList(gpus);
        if (remote.upscaleOn != UpscaleOn::RentedGpu && remote.upscaleOn != UpscaleOn::Both) remote.upscaleOn = UpscaleOn::ThisPc;
        remote.maxPerHour = std::isfinite(remote.maxPerHour) ? std::clamp(remote.maxPerHour, 0.05, 10.0) : RemoteSettings{}.maxPerHour;
        remote.maxPerRun = std::isfinite(remote.maxPerRun) ? std::clamp(remote.maxPerRun, 0.10, 100.0) : RemoteSettings{}.maxPerRun;
        silenced = QuestionNames(silenced);
        if (!std::isfinite(divider)) divider = 0.5;
        divider = std::clamp(divider, 0.0, 1.0);
        // The window clamps it again to its own limits (at least the default, at most 30 % of the window).
        if (!std::isfinite(optionsPaneWidth) || optionsPaneWidth < 0.0) optionsPaneWidth = 0.0;
        optionsPaneWidth = std::min(optionsPaneWidth, 4000.0);
        touch.Normalize();
        for (auto it = secondsPerTile.begin(); it != secondsPerTile.end();)
        {
            if (!std::isfinite(it->second) || it->second <= 0.0 || it->second > 600.0) it = secondsPerTile.erase(it);
            else ++it;
        }
    }

    namespace
    {
        // Values are written as they are, so Windows paths read naturally in the file and can be edited by hand. No
        // setting can hold a line break; one that somehow does is written as a space.
        std::string OneLine(std::string_view s)
        {
            std::string o(s);
            for (char& c : o)
                if (c == '\n' || c == '\r') c = ' ';
            return o;
        }

        std::string Num(double v)
        {
            char buf[64];
            auto r = std::to_chars(buf, buf + sizeof(buf), v);
            return std::string(buf, r.ptr);
        }

        bool ParseInt(std::string_view v, int64_t& out)
        {
            auto r = std::from_chars(v.data(), v.data() + v.size(), out);
            return r.ec == std::errc() && r.ptr == v.data() + v.size();
        }

        bool ParseDouble(std::string_view v, double& out)
        {
            auto r = std::from_chars(v.data(), v.data() + v.size(), out);
            return r.ec == std::errc() && r.ptr == v.data() + v.size();
        }

        std::string_view Trim(std::string_view s)
        {
            while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
            while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
            return s;
        }

        const char* ThemeName(Theme t) { return t == Theme::Dark ? "dark" : t == Theme::Light ? "light" : "system"; }
        const char* ColorFixName(ColorFix c) { return c == ColorFix::Wavelet ? "wavelet" : c == ColorFix::AdaIN ? "adain" : "none"; }
        const char* SharpenName(SharpenMethod m)
        {
            switch (m)
            {
            case SharpenMethod::Unsharp: return "unsharp";
            case SharpenMethod::Deconvolution: return "deconvolution";
            case SharpenMethod::HighPass: return "highpass";
            case SharpenMethod::Wavelet: return "wavelet";
            default: return "bilateral";
            }
        }
        const char* ResizeName(ResizeMode m)
        {
            switch (m)
            {
            case ResizeMode::Width: return "width";
            case ResizeMode::Height: return "height";
            case ResizeMode::WidthAndHeight: return "width_and_height";
            case ResizeMode::LongestSide: return "longest_side";
            case ResizeMode::ShortestSide: return "shortest_side";
            case ResizeMode::Auto: return "auto";
            default: return "none";
            }
        }
        const char* FitName(FitMode f) { return f == FitMode::Stretch ? "stretch" : f == FitMode::Crop ? "crop" : "proportional"; }
        const char* ConditionName(ResizeCondition c)
        {
            return c == ResizeCondition::Always ? "always" : c == ResizeCondition::OnlyIfSmaller ? "only_if_smaller" : "only_if_larger";
        }

        template <class E, size_t N>
        bool ParseEnum(std::string_view v, E& out, const char* (&names)[N])
        {
            for (size_t i = 0; i < N; ++i)
                if (v == names[i]) { out = static_cast<E>(i); return true; }
            return false;
        }

        const char* kThemes[] = {"system", "dark", "light"};
        const char* kLooks[] = {"standard", "ink"};
        const char* kAccents[] = {"windows", "red", "blue", "teal", "gray"};
        const char* kColorFix[] = {"none", "wavelet", "adain"};
        const char* kColorRestore[] = {"never", "auto", "always"};
        const char* kSharpen[] = {"bilateral", "unsharp", "deconvolution", "highpass", "wavelet"};
        const char* kResize[] = {"none", "width", "height", "width_and_height", "longest_side", "shortest_side", "auto", "true_size"};
        const char* kTrainer[] = {"ai_toolkit", "musubi_tuner"};
        const char* kTooSmall[] = {"lower_tier", "x4_then_lower_tier"};
        const char* kFaithful[] = {"reduced", "full"};
        const char* kTiling[] = {"fitted", "grid1024", "fitted_tiles", "fitted_896"};
        const char* kSliderWay[] = {"automatic", "processor", "card"};
        const char* kVaePrecision[] = {"fp16", "bf16"}; // as the record names them (srup_vae_precision_name)
        const char* kFit[] = {"proportional", "stretch", "crop"};
        const char* kCondition[] = {"always", "only_if_larger", "only_if_smaller"};
        const char* kOutputFormat[] = {"png", "jpeg", "webp"};
        const char* kVideoCodec[] = {"h264", "h265"};
        const char* kVideoContainer[] = {"auto", "mp4", "mkv"};
        const char* kVideoEncoder[] = {"auto", "nvidia", "windows"};
        const char* kVideoQuality[] = {"small", "balanced", "high", "highest"};
        const char* kAfterInterrupted[] = {"ask", "leave"};
        const char* kVideoMode[] = {"hd", "fullhd", "2x", "4x"}; // the video module's names (ModeName)
    }

    std::string SerializeSettings(Settings const& s)
    {
        std::ostringstream o;
        auto kv = [&](const char* k, std::string const& v) { o << k << " = " << OneLine(v) << "\n"; };
        auto kw = [&](const char* k, std::wstring const& v) { kv(k, ToUtf8(v)); };
        auto kb = [&](const char* k, bool v) { kv(k, v ? "true" : "false"); };
        auto ki = [&](const char* k, int64_t v) { kv(k, std::to_string(v)); };
        auto kd = [&](const char* k, double v) { kv(k, Num(v)); };

        o << "; SR Upscale settings. Plain text, UTF-8, one \"key = value\" per line. Delete this file to reset.\n";
        kv("theme", ThemeName(s.theme));
        kb("always_on_top", s.alwaysOnTop);
        kv("look", kLooks[static_cast<size_t>(s.look)]);
        kv("accent", kAccents[static_cast<size_t>(s.accent)]);
        kb("advanced", s.advanced);
        kw("model", s.model);
        ki("scale", s.options.scale);
        ki("creativity", s.options.creativity);
        ki("seed", s.options.seed);
        kd("fidelity", s.options.fidelity);
        kd("sharpen", s.options.sharpen);
        kv("sharpen_method", SharpenName(s.options.sharpenMethod));
        kv("color_fix", ColorFixName(s.options.colorFix));
        kv("color_restore", kColorRestore[static_cast<int>(s.options.colorRestore)]);
        kv("color_model", s.options.colorModel);
        kv("color_input", ColorInputKey(s.options.colorInput));
        kd("keep_tint", s.options.keepTint);
        kd("contrast", s.options.contrast);
        kd("film_grain", s.options.filmGrain);
        ki("recolor_strength", s.options.recolorStrength);
        kv("skin_tones", SkinTonesKey(s.options.skinTones));
        kb("rebuild_small_faces", s.options.smallFaces);
        kb("red_eye", s.options.redEye);
        kb("tone", s.options.tone);
        kd("tone_highlights", s.options.toneHighlights);
        kd("tone_shadows", s.options.toneShadows);
        kv("resize_mode", ResizeName(s.options.resize.mode));
        ki("resize_width", s.options.resize.width);
        ki("resize_height", s.options.resize.height);
        kv("resize_fit", FitName(s.options.resize.fit));
        kv("resize_condition", ConditionName(s.options.resize.condition));
        kv("output_size", OutputModeKey(s.options.output.mode));
        ki("output_pixels", s.options.output.pixels);
        ki("output_area", s.options.output.area);
        kb("scale_auto", s.options.scaleAuto);
        kb("true_size", s.options.trueSize);
        kb("resize_expanded", s.resizeExpanded);
        kb("stills_open", s.stillsOpen);
        kb("videos_open", s.videosOpen);
        kv("bucket_trainer", kTrainer[std::clamp(static_cast<int>(s.options.buckets.trainer), 0, 1)]);
        ki("bucket_resolution", s.options.buckets.resolution);
        kv("bucket_too_small", kTooSmall[std::clamp(static_cast<int>(s.options.buckets.tooSmall), 0, 1)]);
        ki("bucket_minimum_tier", s.options.buckets.minimumTier);
        kv("bucket_faithful", kFaithful[std::clamp(static_cast<int>(s.options.buckets.faithful), 0, 1)]);
        ki("bucket_slider", s.options.buckets.slider);
        ki("bucket_creativity", s.options.buckets.creativity);
        ki("files_in_parallel", s.filesInParallel);
        kb("save_automatically", s.saveAutomatically);
        kw("models_folder", s.modelsFolder);
        kw("vae_folder", s.vaeFolder);
        kb("vae_folder_manual", s.vaeFolderManual);
        if (kOldColor && !s.upscaleAdapter.empty()) kv("upscale_adapter", s.upscaleAdapter);
        kv("output_location", s.outputLocation == OutputLocation::Folder     ? "folder"
                              : s.outputLocation == OutputLocation::TreeCopy ? "tree_copy"
                                                                             : "beside_image");
        kw("suffix", s.suffix);
        kw("output_folder", s.outputFolder);
        kv("output_format", kOutputFormat[std::clamp(static_cast<int>(s.outputFormat), 0, 2)]);
        ki("jpeg_quality", s.jpegQuality);
        kw("tree_copy_folder", s.treeCopyFolder);
        kb("save_grey_as_greyscale", s.saveGreyAsGreyscale);
        kv("video_codec", kVideoCodec[std::clamp(static_cast<int>(s.video.codec), 0, 1)]);
        ki("video_h265_bit_depth", s.video.h265BitDepth);
        kv("video_format", kVideoContainer[std::clamp(static_cast<int>(s.video.container), 0, 2)]);
        kv("video_encoder", kVideoEncoder[std::clamp(static_cast<int>(s.video.encoder), 0, 2)]);
        kv("video_quality", kVideoQuality[std::clamp(static_cast<int>(s.video.quality), 0, 3)]);
        kv("video_after_interrupted", kAfterInterrupted[std::clamp(static_cast<int>(s.video.afterInterrupted), 0, 1)]);
        kv("video_mode", kVideoMode[std::clamp(static_cast<int>(s.video.mode), 0, 3)]);
        kb("flash_attention", s.flashAttention);
        kb("int8_attention", s.int8Attention);
        kb("int8_fused", s.int8Fused);
        kv("vae_precision", kVaePrecision[std::clamp(static_cast<int>(s.vaePrecision), 0, 1)]);
        kb("fast_vae", s.fastVae);
        kb("tile_pipeline", s.tilePipeline);
        kb("load_on_demand", s.loadOnDemand);
        ki("earlier_versions", s.earlierVersions);
        ki("mask_expansion", s.maskExpansion);
        ki("mask_feathering", s.maskFeathering);
        kb("show_fidelity", s.showFidelity);
        kv("sliders_drawn_by", kSliderWay[std::clamp(static_cast<int>(s.sliderWay), 0, 2)]);
        kb("after_on_left", s.afterOnLeft);
        std::string silenced;
        for (std::string const& name : QuestionNames(s.silenced)) silenced += (silenced.empty() ? "" : ",") + name;
        kv("silenced_questions", silenced);
        kb("crash_log", s.crashLog);
        kd("tile_overlap", s.overlap);
        kv("tiling", TilingName(s.tiling));
        kv("gpus", JoinGpuList(s.gpus));
        kv("upscale_on", UpscaleOnName(s.remote.upscaleOn));
        kd("remote_max_per_hour", s.remote.maxPerHour);
        kd("remote_max_per_run", s.remote.maxPerRun);
        kw("remote_ignored_file", s.remote.ignoredFile);
        if (s.window.valid)
        {
            kv("window", std::to_string(s.window.x) + "," + std::to_string(s.window.y) + "," + std::to_string(s.window.width) +
                             "," + std::to_string(s.window.height) + "," + (s.window.maximized ? "max" : "normal"));
        }
        kw("last_open_folder", s.lastOpenFolder);
        kw("last_folder_folder", s.lastFolderFolder);
        kw("last_save_folder", s.lastSaveFolder);
        kd("divider", s.divider);
        kd("options_pane_width", s.optionsPaneWidth);
        if (!kOldColor) o << WriteTouchPanel(s.touch);
        for (auto const& [k, v] : s.secondsPerTile) kv("seconds_per_tile", ToUtf8(k) + "=" + Num(v));
        return o.str();
    }

    char const* TilingName(Tiling t) { return kTiling[std::clamp(static_cast<int>(t), 0, 3)]; }
    bool ParseTiling(std::string_view name, Tiling& t) { return ParseEnum(name, t, kTiling); }
    char const* UpscaleOnName(UpscaleOn on) { return on == UpscaleOn::RentedGpu ? "rented_gpu" : on == UpscaleOn::Both ? "both" : "this_pc"; }

    Settings ParseSettings(std::string_view text)
    {
        Settings s;
        bool overlapKnown = false;
        bool sizesKnown = false, earlierBack = false; // "resize_back" of 0.5 and before
        double earlierOverlap = 0.25; // "overlap", written by every version before 0.4.1: 0.25 was its default, not a choice
        if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF && static_cast<unsigned char>(text[1]) == 0xBB &&
            static_cast<unsigned char>(text[2]) == 0xBF)
            text.remove_prefix(3);
        while (!text.empty())
        {
            size_t nl = text.find('\n');
            std::string_view line = text.substr(0, nl);
            text = nl == std::string_view::npos ? std::string_view{} : text.substr(nl + 1);
            line = Trim(line);
            if (line.empty() || line.front() == '#' || line.front() == ';' || line.front() == '[') continue; // INI comments and section lines
            size_t eq = line.find('=');
            if (eq == std::string_view::npos) continue;
            std::string_view key = Trim(line.substr(0, eq));
            std::string value = std::string(Trim(line.substr(eq + 1)));
            std::string_view v = value;
            int64_t i = 0;
            double d = 0;
            auto b = [&](bool& out) { if (v == "true") out = true; else if (v == "false") out = false; };

            if (key == "theme") ParseEnum(v, s.theme, kThemes);
            else if (key == "always_on_top") b(s.alwaysOnTop);
            else if (key == "look") ParseEnum(v, s.look, kLooks);
            else if (key == "accent") ParseEnum(v, s.accent, kAccents);
            else if (key == "advanced") b(s.advanced);
            else if (key == "model") s.model = FromUtf8(v);
            else if (key == "scale" && ParseInt(v, i)) s.options.scale = static_cast<int32_t>(i);
            else if (key == "creativity" && ParseInt(v, i)) s.options.creativity = static_cast<int32_t>(std::clamp<int64_t>(i, -1, 99));
            else if (key == "seed" && ParseInt(v, i)) s.options.seed = i;
            else if (key == "fidelity" && ParseDouble(v, d)) s.options.fidelity = d;
            else if (key == "sharpen" && ParseDouble(v, d)) s.options.sharpen = d;
            else if (key == "sharpen_method") ParseEnum(v, s.options.sharpenMethod, kSharpen);
            else if (key == "color_fix") ParseEnum(v, s.options.colorFix, kColorFix);
            else if (key == "color_restore") ParseEnum(v, s.options.colorRestore, kColorRestore);
            else if (key == "color_model") s.options.colorModel = value;
            else if (key == "keep_tint" && ParseDouble(v, d)) s.options.keepTint = d;
            else if (key == "contrast" && ParseDouble(v, d)) s.options.contrast = d;
            else if (key == "film_grain" && ParseDouble(v, d)) s.options.filmGrain = d;
            else if (key == "recolor_strength" && ParseInt(v, i)) s.options.recolorStrength = static_cast<int32_t>(std::clamp<int64_t>(i, 0, 100));
            else if (key == "color_input") s.options.colorInput = ColorInputFromKey(v, s.options.colorInput);
            else if (key == "skin_tones") s.options.skinTones = SkinTonesFromKey(v, s.options.skinTones);
            else if (key == "rebuild_small_faces") b(s.options.smallFaces);
            else if (key == "red_eye") b(s.options.redEye);
            else if (key == "tone") b(s.options.tone);
            else if (key == "tone_highlights" && ParseDouble(v, d)) s.options.toneHighlights = d;
            else if (key == "tone_shadows" && ParseDouble(v, d)) s.options.toneShadows = d;
            else if (key == "resize_mode") ParseEnum(v, s.options.resize.mode, kResize);
            else if (key == "resize_width" && ParseInt(v, i)) s.options.resize.width = static_cast<int32_t>(std::clamp<int64_t>(i, 0, 1 << 20));
            else if (key == "resize_height" && ParseInt(v, i)) s.options.resize.height = static_cast<int32_t>(std::clamp<int64_t>(i, 0, 1 << 20));
            else if (key == "resize_fit") ParseEnum(v, s.options.resize.fit, kFit);
            else if (key == "resize_condition") ParseEnum(v, s.options.resize.condition, kCondition);
            else if (key == "resize_back") b(earlierBack);
            else if (key == "output_size") sizesKnown = true, ParseOutputMode(v, s.options.output.mode);
            else if (key == "output_pixels" && ParseInt(v, i)) s.options.output.pixels = static_cast<int32_t>(std::clamp<int64_t>(i, 0, 1 << 20));
            else if (key == "output_area" && ParseInt(v, i)) s.options.output.area = static_cast<int32_t>(std::clamp<int64_t>(i, 0, 1 << 20));
            else if (key == "scale_auto") b(s.options.scaleAuto);
            else if (key == "true_size") b(s.options.trueSize);
            else if (key == "resize_expanded") b(s.resizeExpanded);
            else if (key == "stills_open") b(s.stillsOpen);
            else if (key == "videos_open") b(s.videosOpen);
            else if (key == "bucket_trainer") ParseEnum(v, s.options.buckets.trainer, kTrainer);
            else if (key == "bucket_resolution" && ParseInt(v, i)) s.options.buckets.resolution = static_cast<int32_t>(std::clamp<int64_t>(i, 0, 1 << 20));
            else if (key == "bucket_too_small") ParseEnum(v, s.options.buckets.tooSmall, kTooSmall);
            else if (key == "bucket_minimum_tier" && ParseInt(v, i)) s.options.buckets.minimumTier = static_cast<int32_t>(std::clamp<int64_t>(i, 0, 1 << 20));
            else if (key == "bucket_faithful") ParseEnum(v, s.options.buckets.faithful, kFaithful);
            else if (key == "bucket_slider" && ParseInt(v, i)) s.options.buckets.slider = static_cast<int32_t>(std::clamp<int64_t>(i, -1, 99));
            else if (key == "bucket_creativity" && ParseInt(v, i)) s.options.buckets.creativity = static_cast<int32_t>(std::clamp<int64_t>(i, -1, 99));
            else if (key == "files_in_parallel" && ParseInt(v, i)) s.filesInParallel = static_cast<int32_t>(std::clamp<int64_t>(i, 0, 99));
            else if (key == "save_automatically") b(s.saveAutomatically);
            else if (key == "models_folder") s.modelsFolder = FromUtf8(v);
            else if (key == "vae_folder") s.vaeFolder = FromUtf8(v);
            else if (key == "vae_folder_manual") b(s.vaeFolderManual);
            else if (kOldColor && key == "upscale_adapter") s.upscaleAdapter = value;
            else if (key == "output_location")
                s.outputLocation = v == "folder"      ? OutputLocation::Folder
                                   : v == "tree_copy" ? OutputLocation::TreeCopy
                                                      : OutputLocation::BesideImage;
            else if (key == "suffix") s.suffix = FromUtf8(v);
            else if (key == "output_folder") s.outputFolder = FromUtf8(v);
            else if (key == "output_format") ParseEnum(v, s.outputFormat, kOutputFormat);
            else if (key == "jpeg_quality" && ParseInt(v, i)) s.jpegQuality = static_cast<int32_t>(std::clamp<int64_t>(i, -1, 1000));
            else if (key == "tree_copy_folder") s.treeCopyFolder = FromUtf8(v);
            else if (key == "save_grey_as_greyscale") b(s.saveGreyAsGreyscale);
            else if (key == "video_codec") ParseEnum(v, s.video.codec, kVideoCodec);
            else if (key == "video_h265_bit_depth" && ParseInt(v, i)) s.video.h265BitDepth = static_cast<int32_t>(std::clamp<int64_t>(i, 0, 64));
            else if (key == "video_format") ParseEnum(v, s.video.container, kVideoContainer);
            else if (key == "video_encoder") ParseEnum(v, s.video.encoder, kVideoEncoder);
            else if (key == "video_quality") ParseEnum(v, s.video.quality, kVideoQuality);
            else if (key == "video_after_interrupted") ParseEnum(v, s.video.afterInterrupted, kAfterInterrupted);
            else if (key == "video_mode") ParseEnum(v, s.video.mode, kVideoMode);
            else if (key == "flash_attention") b(s.flashAttention);
            else if (key == "int8_attention") b(s.int8Attention);
            else if (key == "int8_fused") b(s.int8Fused);
            else if (key == "vae_precision") ParseEnum(v, s.vaePrecision, kVaePrecision);
            else if (key == "fast_vae") b(s.fastVae);
            else if (key == "tile_pipeline") b(s.tilePipeline);
            else if (key == "load_on_demand") b(s.loadOnDemand);
            else if (key == "show_fidelity") b(s.showFidelity);
            else if (key == "sliders_drawn_by") ParseEnum(v, s.sliderWay, kSliderWay);
            else if (key == "mask_expansion" && ParseInt(v, i)) s.maskExpansion = static_cast<int32_t>(std::clamp<int64_t>(i, -1, 100));
            else if (key == "mask_feathering" && ParseInt(v, i)) s.maskFeathering = static_cast<int32_t>(std::clamp<int64_t>(i, -1, 100));
            else if (key == "earlier_versions" && ParseInt(v, i)) s.earlierVersions = static_cast<int32_t>(std::clamp<int64_t>(i, 0, 100000));
            else if (key == "after_on_left") b(s.afterOnLeft);
            else if (key == "silenced_questions")
            {
                s.silenced.clear();
                for (std::string_view rest = v; !rest.empty();)
                {
                    size_t const end = rest.find(',');
                    s.silenced.push_back(std::string(Trim(rest.substr(0, end))));
                    rest = end == std::string_view::npos ? std::string_view{} : rest.substr(end + 1);
                }
            }
            else if (key == "crash_log") b(s.crashLog);
            else if (key == "tile_overlap" && ParseDouble(v, d)) s.overlap = d, overlapKnown = true;
            else if (key == "overlap" && ParseDouble(v, d)) earlierOverlap = d;
            else if (key == "tiling") ParseTiling(v, s.tiling);
            else if (key == "gpus") s.gpus = SplitGpuList(v);
            else if (key == "upscale_on")
                s.remote.upscaleOn = v == UpscaleOnName(UpscaleOn::RentedGpu) ? UpscaleOn::RentedGpu : v == UpscaleOnName(UpscaleOn::Both) ? UpscaleOn::Both : UpscaleOn::ThisPc;
            else if (key == "remote_max_per_hour" && ParseDouble(v, d)) s.remote.maxPerHour = d;
            else if (key == "remote_max_per_run" && ParseDouble(v, d)) s.remote.maxPerRun = d;
            else if (key == "remote_ignored_file") s.remote.ignoredFile = FromUtf8(v);
            else if (key == "window")
            {
                int64_t f[4];
                std::string_view rest = v;
                bool ok = true;
                for (int k = 0; k < 4 && ok; ++k)
                {
                    size_t c = rest.find(',');
                    ok = c != std::string_view::npos && ParseInt(rest.substr(0, c), f[k]);
                    if (ok) rest = rest.substr(c + 1);
                }
                if (ok && f[2] > 0 && f[3] > 0 && f[2] < 100000 && f[3] < 100000 && std::abs(f[0]) < 100000 && std::abs(f[1]) < 100000)
                {
                    s.window = {true, static_cast<int32_t>(f[0]), static_cast<int32_t>(f[1]), static_cast<int32_t>(f[2]),
                                static_cast<int32_t>(f[3]), rest == "max"};
                }
            }
            else if (key == "last_open_folder") s.lastOpenFolder = FromUtf8(v);
            else if (key == "last_folder_folder") s.lastFolderFolder = FromUtf8(v);
            else if (key == "last_save_folder") s.lastSaveFolder = FromUtf8(v);
            else if (key == "divider" && ParseDouble(v, d)) s.divider = d;
            else if (key == "options_pane_width" && ParseDouble(v, d)) s.optionsPaneWidth = d;
            else if (!kOldColor && ReadTouchPanel(s.touch, key, v)) {}
            else if (key == "seconds_per_tile")
            {
                size_t e = v.rfind('=');
                if (e != std::string_view::npos && e > 0 && ParseDouble(v.substr(e + 1), d))
                    s.secondsPerTile[FromUtf8(v.substr(0, e))] = d;
            }
        }
        // Until 0.5 these two were among what Advanced hides: with it off they had no effect, and an update does not switch them on.
        bool const earlierSize = s.options.resize.mode == ResizeMode::TrueSize;
        if (earlierSize) s.options.resize.mode = ResizeMode::None;
        if (!sizesKnown && s.advanced)
        {
            if (earlierSize) s.options.trueSize = true;
            if (earlierBack) s.options.output.mode = OutputMode::Original;
        }
        if (!overlapKnown && std::abs(earlierOverlap - 0.25) > 1e-6) s.overlap = earlierOverlap;
        s.Normalize();
        return s;
    }

#ifdef _WIN32 // the file is the application's
    Settings LoadSettings(std::wstring const& path)
    {
        std::ifstream f(path, std::ios::binary);
        if (!f)
        {
            Settings s;
            if (GetFileAttributesW(path.c_str()) == INVALID_FILE_ATTRIBUTES && GetLastError() == ERROR_FILE_NOT_FOUND) s.advanced = kAdvancedAtFirstStart;
            s.Normalize();
            return s;
        }
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        return ParseSettings(text);
    }

    bool SaveSettings(std::wstring const& path, Settings const& s)
    {
        std::string text = SerializeSettings(s);
        std::wstring tmp = path + L".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return false;
            f.write(text.data(), static_cast<std::streamsize>(text.size()));
            f.close(); // writes what the stream still holds: a full disk shows only here
            if (!f)
            {
                DeleteFileW(tmp.c_str());
                return false;
            }
        }
        if (!MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        {
            DeleteFileW(tmp.c_str());
            return false;
        }
        return true;
    }
#endif
}
