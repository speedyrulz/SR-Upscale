// Application settings: every option of the main window and the Settings dialog, plus remembered state.
// Stored as SRUpscale.ini beside the executable: UTF-8 "key = value" lines (UI design, section 2), so the folder stays portable.
// Plain C++ with no WinRT dependency, so it can be tested on its own.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "CardPace.h"
#include "TouchPanel.h"

namespace srup_app
{
    enum class Theme { System = 0, Dark = 1, Light = 2 };
    // Settings > Theme (Looks.h). Ink: black or white panels, and what is chosen is inverted. The colors are in the order of the list there.
    enum class Look { Standard = 0, Ink = 1 };
    enum class Accent { Windows = 0, Red = 1, Blue = 2, Teal = 3, Gray = 4 };
    enum class ColorFix { None = 0, Wavelet = 1, AdaIN = 2 };
    enum class SharpenMethod { Bilateral = 0, Unsharp = 1, Deconvolution = 2, HighPass = 3, Wavelet = 4 };
    // Auto: "Auto (training buckets)", each picture cropped and sized for its training bucket (Buckets.h).
    // TrueSize: in effect only (MainWindow::InEffect); the setting is UpscaleOptions::trueSize.
    enum class ResizeMode { None = 0, Width = 1, Height = 2, WidthAndHeight = 3, LongestSide = 4, ShortestSide = 5, Auto = 6, TrueSize = 7 };
    enum class FitMode { Proportional = 0, Stretch = 1, Crop = 2 };
    enum class ResizeCondition { Always = 0, OnlyIfLarger = 1, OnlyIfSmaller = 2 };
    enum class OutputLocation { BesideImage = 0, Folder = 1, TreeCopy = 2 }; // TreeCopy: TreeCopy.h
    enum class OutputFormat { Png = 0, Jpeg = 1, Webp = 2 }; // the result file type (JPEG: 4:4:4; WebP: lossless)
    // "Restore colors" (ColorRestore.h): when the colour model's correction of a faded print is applied after the model.
    enum class ColorRestoreMode { Never = 0, Auto = 1, Always = 2 };
    // How a picture is cut into tiles (srup_tiling): fitted to the picture (the default; with Flash the whole picture in one
    // pass, when the card has the memory), fitted and never in one pass, or as earlier versions did, to reproduce their
    // results: the 1024 grid, and the fitted tiles of 0.4.0 and before. The files have the names (TilingName), not the numbers.
    enum class Tiling { Fitted = 0, Grid1024 = 1, FittedTiles = 2, Fitted896 = 3 };
    char const* TilingName(Tiling t);
    bool ParseTiling(std::string_view name, Tiling& t); // false, and `t` as it was: not a name
    // The least overlap: 96 pixels for the tiles fitted now, below which their seams show.
    constexpr double kMinOverlap = 0.10;
    constexpr double MinOverlap(Tiling t) { return t == Tiling::Grid1024 || t == Tiling::Fitted896 ? 0.05 : kMinOverlap; }
    // The arithmetic of the VAE (srup_vae_precision; the same numbers): FP16, the engine's default, or BF16, which gives
    // the results made before the FP16 VAE byte for byte. Chosen at load: a change loads the model again.
    enum class VaePrecision { Fp16 = 0, Bf16 = 1 };
    // "Upscale on" in the options pane, in its order: where pictures are upscaled. Both: they share the pictures of a run (SplitRun.h). Videos are
    // always upscaled here.
    enum class UpscaleOn { ThisPc = 0, RentedGpu = 1, Both = 2 };
    char const* UpscaleOnName(UpscaleOn on); // in the settings file

    struct WindowPlacement
    {
        bool valid = false;
        int32_t x = 0, y = 0, width = 0, height = 0; // physical pixels, outer window rectangle
        bool maximized = false;
    };

    // "Output size" (OutputSize.h): how large a result is saved. Original: "Same as original".
    enum class OutputMode { Upscaled = 0, Original = 1, LongestSide = 2, ShortestSide = 3, Width = 4, Height = 5, Area = 6 };
    struct OutputSettings
    {
        OutputMode mode = OutputMode::Upscaled;
        int32_t pixels = 1920; // of a side
        int32_t area = 1024;   // of Area: as many pixels as a square with this side
        bool SameAs(OutputSettings const& o) const { return mode == o.mode && (!Numbered() || Number() == o.Number()); }
        bool Numbered() const { return mode >= OutputMode::LongestSide; }
        int32_t Number() const { return mode == OutputMode::Area ? area : pixels; }
        bool operator==(OutputSettings const&) const = default;
    };

    // The pre-resize settings (AGSoft's set, UI design section 3.3).
    struct ResizeSettings
    {
        ResizeMode mode = ResizeMode::None;
        int32_t width = 1024;
        int32_t height = 1024;
        FitMode fit = FitMode::Proportional;
        ResizeCondition condition = ResizeCondition::OnlyIfLarger;
        double keep = 0; // True size: percent of the side length, set by hand; 0: as measured. Each photo's own (MainWindow::m_trueKeep), never saved
        bool operator==(ResizeSettings const&) const = default;
    };

    // "Auto (training buckets)" (Settings > Advanced; Buckets.h): the trainer whose buckets are used, the target tier and the
    // lowest one, what a source too small for x2 gets, the size of the faithful recipe, the slider of the choice between
    // the cheap and the faithful recipe, and the mode's own Creativity.
    enum class Trainer { AiToolkit = 0, Musubi = 1 };
    enum class TooSmall { LowerTier = 0, X4ThenLowerTier = 1 };
    enum class FaithfulSize { Reduced = 0, Full = 1 };

    struct BucketSettings
    {
        Trainer trainer = Trainer::AiToolkit;
        int32_t resolution = 1024;  // the target tier: 2048, 1536, 1280, 1024, 768 or 512
        TooSmall tooSmall = TooSmall::LowerTier;
        int32_t minimumTier = 512;  // a tier of the ladder, not above the resolution
        FaithfulSize faithful = FaithfulSize::Reduced;
        int32_t slider = 1;         // 0 faster .. 2 more faithful
        int32_t creativity = 1;     // 0..8, used instead of the ordinary Creativity in this mode
        bool operator==(BucketSettings const&) const = default;
    };

    // Skin tones (SkinTones.h): skin whose colour is too strong made calmer; Auto only where it is needed. As srup_skin_level.
    enum class SkinTones { Off = 0, Auto = 1, Low = 2, Medium = 3, High = 4 };
    // "off", "auto", "low", "medium", "high": in the settings file and in the record.
    char const* SkinTonesKey(SkinTones level);
    SkinTones SkinTonesFromKey(std::string_view key, SkinTones otherwise);

    // "Treat as" (TreatAs.h): whether the color model gets a photo with its own colours (AsIs: "Color"). Auto: as each photo and model need it.
    enum class ColorInput { Auto = 0, BlackAndWhite = 1, AsIs = 2 };
    // "auto", "black_and_white", "as_is": in the settings file and in the record.
    char const* ColorInputKey(ColorInput input);
    ColorInput ColorInputFromKey(std::string_view key, ColorInput otherwise);

    // Options that change pixels and travel in the parameter record (with the engine choices).
    constexpr int32_t kMaxPasses = 5;

    struct UpscaleOptions
    {
        int32_t scale = 2;       // 1, 2 or 4
        bool ultra = false;      // Ultra upscale (Ultra.h). No setting: the window says when an upscale is one (MainWindow::InEffect)
        bool twice = false;      // 16x: 4x, and that result 4x again (TwoPasses.h). Not kept: `scale` holds the choice it goes back to
        bool evenBlur = false;   // 16x as it was made before its blur followed the photo: for a picture opened again. Not kept either
        int32_t passes = 1;      // 1..kMaxPasses: a picture is upscaled so many times, each time from the result before (Sizes.h: EarlierPasses)
        bool passesResize = false; // that result brought back to the first pass's input size before it is upscaled again
        int32_t creativity = 4;  // 0..8
        int64_t seed = 42;       // -1 = new random seed per upscale
        double fidelity = 0.0;   // 0..1, step 0.05; 0 while its slider is hidden (Settings::showFidelity)
        double sharpen = 0.20;   // 0..2, step 0.05
        SharpenMethod sharpenMethod = SharpenMethod::Bilateral;
        ColorFix colorFix = ColorFix::None;
        ColorRestoreMode colorRestore = ColorRestoreMode::Never;
        std::string colorModel;  // the id of the Color model list's entry ("signal-vintage-2"); empty = the first one found
        ColorInput colorInput = ColorInput::Auto;
        double keepTint = 0.0;   // 0..1, step 0.05: share of the original's tint given back by the colour restoration
        double contrast = 0.5;   // 0..1, step 0.05: of a guided colorizer (Adapters.h): from the photo's own tones to those it proposes
        double filmGrain = 0;    // 0..1, step 0.05: the photo's own grain on a photo drawn anew in black and white
        int32_t recolorStrength = 70; // 0..100 %: the colours of a photo painted from its own ones, or drawn anew (MainWindow.Paint.cpp); Settings > Advanced
        SkinTones skinTones = SkinTones::Auto;
        bool smallFaces = true;  // Small face fix (FaceRules.h)
        bool redEye = false;     // Red eye removal (RedEyes.h)
        bool tone = false;       // Recover tones
        std::string toneModel;   // the tone adapter a result was made with, from its record; not a setting: the latest version here is used
        double toneHighlights = 1.0, toneShadows = 1.0; // 0..1.5, step 0.05
        ResizeSettings resize;
        OutputSettings output;   // the last step, after Sharpen; not in Auto (training buckets)
        bool scaleAuto = false;  // Auto of Scale, with a size that has a number: MainWindow::InEffect puts each photo's own into `scale`
        bool trueSize = false;   // True size (TrueSize.h): `resize` is not used then
        BucketSettings buckets; // with resize.mode Auto
        bool operator==(UpscaleOptions const&) const = default;
    };
    // The same without what the Advanced button hides: an upscale by model, scale, Creativity and size alone. What only says how one of these steps is
    // done stays as it is, for with the step off it does nothing; so this is what switching each of them off by hand gives.
    UpscaleOptions SimpleOptions(UpscaleOptions o);
    // The ones that are on screen then, for the steps of undo: scale, 16x, Creativity, the sizes, and the seed.
    void TakeSimpleOptions(UpscaleOptions& to, UpscaleOptions const& from);

    // Settings > Video (video plan, section 5, work package V5). How an upscaled video is encoded; the output mode (HD,
    // Full HD, 2x, 4x) belongs to each job: `mode` here is only the one a new video starts with, the last one chosen in
    // the options pane. VideoOptions.h resolves these choices against the encoders that work.
    enum class VideoMode { Hd = 0, FullHd = 1, X2 = 2, X4 = 3 }; // as the video module's OutputMode
    enum class VideoCodec { H264 = 0, H265 = 1 };
    enum class VideoContainer { Automatic = 0, Mp4 = 1, Mkv = 2 }; // Automatic: MP4, or MKV when the source needs it
    enum class VideoEncoder { Automatic = 0, Nvidia = 1, Windows = 2 }; // Windows: Media Foundation's H.264 on the CPU
    // Named quality levels, smallest file first; the encoder settings behind each are calibrated by the video module.
    enum class VideoQuality { Small = 0, Balanced = 1, High = 2, Highest = 3 };
    // After a run that was interrupted (paused by closing the app, or a crash): offer the rewrite as a standard MP4 when
    // the job is finished, or leave the fragmented file as it is.
    enum class AfterInterrupted { Ask = 0, Leave = 1 };

    struct VideoSettings
    {
        VideoCodec codec = VideoCodec::H264;
        // The bit depth used with H.265: 8 or 10. H.264 is always 8-bit (VideoOptions.h: EffectiveBitDepth), so this keeps
        // the user's H.265 choice while H.264 is selected.
        int32_t h265BitDepth = 10;
        VideoContainer container = VideoContainer::Automatic;
        VideoEncoder encoder = VideoEncoder::Automatic;
        VideoQuality quality = VideoQuality::High; // the level matching CRF 18 of the clip test
        AfterInterrupted afterInterrupted = AfterInterrupted::Ask;
        VideoMode mode = VideoMode::FullHd;
        bool operator==(VideoSettings const&) const = default;
    };

    // Rented GPU (RemotePlan.h): the choice of the options pane and Settings > Remote. The vast.ai key is not here: only
    // Windows' Credential Manager keeps it (VastWin.h).
    struct RemoteSettings
    {
        UpscaleOn upscaleOn = UpscaleOn::ThisPc;
        double maxPerHour = 0.50;  // dollars, 0.05..10
        double maxPerRun = 2.00;   // dollars, 0.10..100
        std::wstring ignoredFile;  // of machines never to rent; empty: none
        bool operator==(RemoteSettings const&) const = default;
    };

    struct Settings
    {
        // Main window
        // The look of the RulZ AI Tools: dark, Ink with red. A file without these lines, or with a value that is none of them, gets these.
        Theme theme = Theme::Dark; // Light and System are offered
        Look look = Look::Ink;
        Accent accent = Accent::Red;
        std::wstring model; // the selected checkpoint's full path
        UpscaleOptions options;
        int32_t filesInParallel = 2; // 1..8
        bool saveAutomatically = true; // off: a result waits for Save as
        bool resizeExpanded = false;
        // The options pane's groups (PaneGroups.h): open or closed as last left; at the first start Stills open.
        bool stillsOpen = true;
        bool videosOpen = false;

        // Settings dialog: models
        std::wstring modelsFolder;              // empty = "models" beside the executable; relative = inside the application's folder
        std::wstring vaeFolder;                 // where the VAE was found or chosen; empty = not settled yet (searched)
        bool vaeFolderManual = false;           // chosen by hand: never searched again
        // No control of its own, only in the file and in a build with the earlier colour methods (OldColor.h), for comparing: the id
        // of the adapter for the tiles of painted photos, a signal or a LoRA; empty: the latest signal.
        std::string upscaleAdapter;

        // Settings dialog: output
        OutputLocation outputLocation = OutputLocation::BesideImage;
        std::wstring suffix = L"upscaled";
        std::wstring outputFolder;
        OutputFormat outputFormat = OutputFormat::Png;
        int32_t jpegQuality = 95;               // 1..100, JPEG only
        std::wstring treeCopyFolder;            // where a copy of a folder tree goes; empty = beside the source folder
        bool saveGreyAsGreyscale = false;       // a black-and-white source gives a one-channel result (Grey.h)

        // Settings dialog: video
        VideoSettings video;

        // Settings dialog: engine (owner's defaults, UI design section 8)
        bool flashAttention = true; // off = the reference kernel
        bool int8Attention = false;
        bool int8Fused = true;      // off = dequantized at load (INT8 files only)
        VaePrecision vaePrecision = VaePrecision::Fp16;
        bool fastVae = false;       // TAEF1 instead of the VAE once it is in the list (faster; a little darker, grainier)
        bool tilePipeline = true;   // srup_run_options.tile_pipeline: the same pixels, faster, more graphics memory
        // Settings, Advanced: the app loads the model by itself only once a file is in the list, not at its start, so that
        // it leaves a busy graphics card alone until there is something to do.
        bool loadOnDemand = true;
        // Settings, Advanced: how many earlier versions of the picture shown stay in memory, so that undo shows them at once
        // (MainWindow.Versions.cpp). 0..20; 0 = none: undo upscales again. Fewer when the memory is short. The steps of undo have
        // a limit of their own (EditSteps.h).
        int32_t earlierVersions = 5;
        bool showFidelity = false;  // Settings, Advanced: the Fidelity slider. While it is hidden, options.fidelity is 0
        // How the sliders of Touch-up get into the viewer's pictures: "sliders_drawn_by" in the file, automatic, processor or card. Not in the dialog.
        SliderWay sliderWay = SliderWay::Automatic;
        // The questions that are not asked any more ("Never ask again"), by name; Settings, Advanced has them all asked again.
        std::vector<std::string> silenced;
        bool Silenced(std::string_view question) const;
        void Silence(std::string_view question);
        bool crashLog = false;      // SRUpscale.log beside the program (Settings, Advanced; CrashLog.h): off, no logs at all
        double overlap = 0.10;      // MinOverlap(tiling)..0.75, step 0.05; "tile_overlap" in the file (before 0.4.1 "overlap", 0.25 by default)
        Tiling tiling = Tiling::Fitted; // Settings, Advanced
        // CPU threads for the work beside the GPU: the colour estimates of a picture (one model per thread) and the
        // viewer's redraw after a change of the operations (one tile per thread). Not in the dialog or the settings
        // file yet (a later "Advanced" setting).
        int32_t threadCount = 8;
        // The graphics cards the engine uses: card UUIDs (32 lowercase hex characters each), at most 8, in the order
        // chosen. Empty = the default, CUDA device 0 (Gpus.h resolves it against the cards present).
        std::vector<std::string> gpus;

        // Settings dialog: remote (and "Upscale on")
        RemoteSettings remote;

        // Remembered state
        WindowPlacement window;
        std::wstring lastOpenFolder;
        std::wstring lastFolderFolder;
        std::wstring lastSaveFolder;
        double divider = 0.5; // before | after divider, fraction of the viewer width
        bool afterOnLeft = false; // the sides swapped: "after" left of the divider, "before" right of it
        double optionsPaneWidth = 0.0; // width of the options pane in effective pixels; 0 = the default (fits its contents)
        TouchPanel touch; // the Touch-up panel's
        // The Advanced button. Off: `options` stay the user's own, and what is computed goes by SimpleOptions of them (MainWindow::InEffect); no
        // touch-up is applied. A file without the key was written by a version that had everything on screen: on.
        bool advanced = true;
        std::map<std::wstring, double> secondsPerTile; // per 1024 x 1024 tile; key: model fingerprint + "|x" + scale

        // Clamps every value into its documented range; called after loading.
        void Normalize();
    };

    inline constexpr bool kAdvancedAtFirstStart = false; // `advanced` when there is no settings file at all
    inline constexpr std::string_view kUltraQuestion = "ultra_upscale"; // before an Ultra upscale, which takes long
    inline constexpr std::string_view kTouchLossQuestion = "lose_touch_ups"; // before touch-ups that are in no saved picture are gone

    // Serialisation. Unknown keys and malformed lines are ignored; missing keys keep their defaults.
    std::string SerializeSettings(Settings const& s);
    Settings ParseSettings(std::string_view text);

    // File access. Load returns defaults if the file does not exist (a first start: kAdvancedAtFirstStart) or cannot be read. Save writes a temporary file
    // in the same folder and renames it over the old one; returns false on failure.
    Settings LoadSettings(std::wstring const& path);
    bool SaveSettings(std::wstring const& path, Settings const& s);

    // The extension a result of this format gets: ".png", ".jpg" or ".webp".
    wchar_t const* OutputExtension(OutputFormat f);

    // Small helpers shared with the rest of the application.
    std::string ToUtf8(std::wstring_view w);
    std::wstring FromUtf8(std::string_view s);
    double SnapToStep(double v, double lo, double hi, double step);
}
