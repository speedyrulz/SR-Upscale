#pragma once
#include "MainWindow.g.h"

#include "Adapters.h"
#include "ColorRestore.h"
#include "Colorize.h"
#include "Compose.h"
#include "Buckets.h"
#include "Divider.h"
#include "Downloader.h"
#include "Grey.h"
#include "Engine.h"
#include "Gpus.h"
#include "ImageDecode.h"
#include "ModelCatalog.h"
#include "ModelPage.h"
#include "ModelsHost.h"
#include "OldColor.h"
#include "RemotePlan.h"
#include "RemoteRun.h"
#include "Restore.h"
#include "RunPipeline.h"
#include "Queue.h"
#include "Settings.h"
#include "Sizes.h"
#include "SkinTones.h"
#include "TestSources.h"
#include "TreeCopy.h"
#include "VideoJob.h"
#include "VideoPlayer.h"
#include "ViewMath.h"
#include "ViewRenderer.h"

#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <optional>
#include <set>
#include <ShObjIdl_core.h>
#include <map>
#include <memory>
#include <unordered_map>

namespace winrt::SRUpscale::implementation
{
    // A single PNG given on its own: its record, if any, and its original (UI design 6.2).
    struct DroppedResult
    {
        std::wstring path;
        srup_record_state state = SRUP_RECORD_NONE;
        bool parsed = false;
        srup_app::RecordSettings settings;
        std::wstring original; // "" when not found beside it with the recorded hash
    };
    DroppedResult ReadDroppedResult(std::wstring const& path); // any thread
    bool HasResultRecord(std::wstring const& path);           // any thread

    // From a worker thread: `f` on the window's, for what the window waits for. As long as there is no memory for that it tries again.
    void TellWindow(Microsoft::UI::Dispatching::DispatcherQueue const& window, Microsoft::UI::Dispatching::DispatcherQueueHandler const& f) noexcept;

    // The options of a picture upscaled on a rented GPU in place of the user's, while its result is saved or reported: saving
    // reads the settings. Everything between the two ends runs through on the UI thread: it must not wait, nor open a window.
    // `test`: with the stand-in for vast.ai; a made-up result gets a name of its own and never lands in a tree copy.
    class WithOptions
    {
    public:
        WithOptions(srup_app::Settings& settings, srup_app::UpscaleOptions const& options, bool test)
            : m_settings(settings), m_options(options), m_suffix(test ? settings.suffix + L"_TEST" : settings.suffix), m_location(settings.outputLocation)
        {
            static_assert(std::is_nothrow_swappable_v<srup_app::UpscaleOptions>);
            std::swap(settings.options, m_options); // nothing throws once the user's are touched: they would not come back
            settings.suffix.swap(m_suffix);
            if (test && settings.outputLocation == srup_app::OutputLocation::TreeCopy) settings.outputLocation = srup_app::OutputLocation::BesideImage;
        }
        ~WithOptions()
        {
            m_settings.options = std::move(m_options);
            m_settings.suffix = std::move(m_suffix);
            m_settings.outputLocation = m_location;
        }
        WithOptions(WithOptions const&) = delete;
        WithOptions& operator=(WithOptions const&) = delete;

    private:
        srup_app::Settings& m_settings;
        srup_app::UpscaleOptions m_options;
        std::wstring m_suffix;
        srup_app::OutputLocation m_location;
    };
}

namespace winrt::SRUpscale::implementation
{
    struct MainWindow : MainWindowT<MainWindow>, srup_app::ModelsHost
    {
        MainWindow();
        void InitializeComponent();

        // Command row
        void OnOpenClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnOpenFolderClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnSaveAsClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnEjectClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnThemeClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        Windows::Foundation::IAsyncAction OnSettingsClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        // Opens Settings; `downloads`: at Models, with the download choice focused ("Download models..."); `remote`: at Remote.
        winrt::fire_and_forget OpenSettings(bool downloads, bool video = false, std::optional<srup_app::PageGroup> wanted = {},
                                            bool remote = false); // `wanted`: the list of adapters opened there
        void OnDownloadModelsClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&) { OpenSettings(true); }

        // Keyboard accelerators
        void OnAcceleratorOpen(Microsoft::UI::Xaml::Input::KeyboardAccelerator const&, Microsoft::UI::Xaml::Input::KeyboardAcceleratorInvokedEventArgs const&);
        void OnAcceleratorOpenFolder(Microsoft::UI::Xaml::Input::KeyboardAccelerator const&, Microsoft::UI::Xaml::Input::KeyboardAcceleratorInvokedEventArgs const&);
        void OnAcceleratorSaveAs(Microsoft::UI::Xaml::Input::KeyboardAccelerator const&, Microsoft::UI::Xaml::Input::KeyboardAcceleratorInvokedEventArgs const&);
        void OnAcceleratorUpscale(Microsoft::UI::Xaml::Input::KeyboardAccelerator const&, Microsoft::UI::Xaml::Input::KeyboardAcceleratorInvokedEventArgs const&);
        void OnAcceleratorCancel(Microsoft::UI::Xaml::Input::KeyboardAccelerator const&, Microsoft::UI::Xaml::Input::KeyboardAcceleratorInvokedEventArgs const&);
        void OnAcceleratorPaste(Microsoft::UI::Xaml::Input::KeyboardAccelerator const&, Microsoft::UI::Xaml::Input::KeyboardAcceleratorInvokedEventArgs const&);
        void OnAcceleratorUndo(Microsoft::UI::Xaml::Input::KeyboardAccelerator const&, Microsoft::UI::Xaml::Input::KeyboardAcceleratorInvokedEventArgs const&);
        void OnAcceleratorRedo(Microsoft::UI::Xaml::Input::KeyboardAccelerator const&, Microsoft::UI::Xaml::Input::KeyboardAcceleratorInvokedEventArgs const&);
        void OnAcceleratorCopy(Microsoft::UI::Xaml::Input::KeyboardAccelerator const&, Microsoft::UI::Xaml::Input::KeyboardAcceleratorInvokedEventArgs const&);

        // Options pane
        void OnModelChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnModelDropDownOpened(Windows::Foundation::IInspectable const&, Windows::Foundation::IInspectable const&);
        void OnModelDropDownClosed(Windows::Foundation::IInspectable const&, Windows::Foundation::IInspectable const&);
        void OnScaleClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnSliderChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::Primitives::RangeBaseValueChangedEventArgs const&);
        void OnValueBoxChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);

        // Divider between the options pane and the viewer
        void OnBodySizeChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::SizeChangedEventArgs const&);
        void OnSplitterPressed(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const&);
        void OnSplitterMoved(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const&);
        void OnSplitterReleased(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const&);
        void OnSplitterCaptureLost(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const&);
        void OnSplitterEntered(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const&);
        void OnSplitterExited(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const&);
        void OnSplitterKeyDown(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::KeyRoutedEventArgs const&);
        void OnSplitterDoubleTapped(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::DoubleTappedRoutedEventArgs const&);
        void OnSeedChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        void OnDiceClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnComboChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnToneToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnToneDownloadClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnColorModelListOpened(Windows::Foundation::IInspectable const&, Windows::Foundation::IInspectable const&) { m_colorListOpen = true; }
        void OnColorModelListClosed(Windows::Foundation::IInspectable const&, Windows::Foundation::IInspectable const&);
        void OnColorDownloadRow(int32_t row);
        void OnResizeNumberChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        void OnResizeExpanding(Microsoft::UI::Xaml::Controls::Expander const&, Microsoft::UI::Xaml::Controls::ExpanderExpandingEventArgs const&);
        void OnResizeCollapsed(Microsoft::UI::Xaml::Controls::Expander const&, Microsoft::UI::Xaml::Controls::ExpanderCollapsedEventArgs const&);
        void OnParallelChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        void OnResizeBackToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnSaveAutoToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnUpscaleOnChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnUpscaleClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);

        // Viewer, messages, queue
        void OnZoomModeClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnSwapSidesClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void PlaceSides();
        void ShowSides(bool both);
        void ToggleAfterOnly(); // a right-click: the upscaled side alone, or both again
        void NewPicture();      // one was opened: what lasts only for the picture before it goes
        // The video player's controls (MainWindow.Player.cpp)
        void OnPlayClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnFrameStepClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnTimelineValueChanged(Windows::Foundation::IInspectable const&,
                                    Microsoft::UI::Xaml::Controls::Primitives::RangeBaseValueChangedEventArgs const&);
        void OnTimelineKeyDown(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::KeyRoutedEventArgs const&);
        void OnTimelineSizeChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::SizeChangedEventArgs const&);
        void OnPauseVideoClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnVideoModeChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnVideoQualityChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnVideoEncodingClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnPaneGroupExpanding(Microsoft::UI::Xaml::Controls::Expander const&, Microsoft::UI::Xaml::Controls::ExpanderExpandingEventArgs const&);
        void OnPaneGroupCollapsed(Microsoft::UI::Xaml::Controls::Expander const&, Microsoft::UI::Xaml::Controls::ExpanderCollapsedEventArgs const&);
        void OnRowContinueClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnCancelJobClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnRowDiscardClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnQueueContinueClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnQueueDiscardClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnQueueRewriteClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnIncludeSkippedClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnQueueSelectionChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnQueueKeyDown(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::KeyRoutedEventArgs const&);
        void OnQueueMenuOpening(Windows::Foundation::IInspectable const&, Windows::Foundation::IInspectable const&);
        void OnQueueShowInFolderClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnQueueRemoveClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnQueueClearClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnQueueMenuClosed();
        Microsoft::UI::Xaml::Controls::MenuFlyout QueueMenu();
        void OnQueuePointerMoved(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const&);
        void OnQueuePointerReleased(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const&);
        void OnQueueContextRequested(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::ContextRequestedEventArgs const&);
        void ShowQueueMenu(Microsoft::UI::Xaml::Controls::ListViewItem const& row, Windows::Foundation::Point const* at, bool retry = false);
        void OnQueueMenuOpened();
        Microsoft::UI::Xaml::Controls::ListViewItem QueueRowAt(Windows::Foundation::Point windowPoint);

        // Mouse messages posted straight to the window by mouse utilities (MainWindow.Input.cpp)
        void InstallLegacyMouseHook();
        void FixPopupCursor();
        static LRESULT CALLBACK LegacyMouseProc(HWND, UINT, WPARAM, LPARAM, UINT_PTR, DWORD_PTR);
        Windows::Foundation::Point XamlPointFromScreen(POINT screen);
        bool LegacyContextMenu(POINT screen);
        bool LegacyWheel(POINT screen, int delta, bool horizontal);

        // Viewer (MainWindow.Viewer.cpp)
        void OnViewerPointerPressed(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const&);
        void OnViewerPointerMoved(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const&);
        void OnViewerPointerReleased(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const&);
        void OnViewerPointerCanceled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const&);
        void OnViewerWheel(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const&);
        void OnViewerKeyDown(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::KeyRoutedEventArgs const&);
        bool ViewerWheelAt(Windows::Foundation::Point windowPoint, int delta);

        // Drag and drop anywhere on the window
        void OnDragOver(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::DragEventArgs const&);
        winrt::fire_and_forget OnDrop(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::DragEventArgs const&);

        // srup_app::ModelsHost: the Settings dialog's view of the models and downloads (MainWindow.Models.cpp).
        srup_app::ModelCatalog const& Catalog() const override { return m_catalog; }
        bool CatalogPending() const override { return m_scanPending; }
        bool Installed(srup_app::DownloadFile const& f) const override;
        bool Superseded(srup_app::DownloadFile const& f) const override;
        std::optional<srup_app::Downloader::Status> DownloadState(srup_app::DownloadFile const& f) const override;
        std::vector<srup_app::Downloader::Status> Downloads() const override
        {
            return m_downloader ? m_downloader->All() : std::vector<srup_app::Downloader::Status>{};
        }
        srup_app::DownloadFile const* Needed(srup_app::DownloadFile const& f) const override;
        srup_app::PageView const& Page() const override { return m_page; }
        void ReadPage() override;
        void StartDownload(srup_app::DownloadFile const& f) override;
        void PauseDownload(srup_app::DownloadFile const& f) override;
        void CancelDownload(srup_app::DownloadFile const& f) override;
        void ChangeModelsFolder(std::wstring const& folder) override;
        void ChangeVaeFolder(std::wstring const& folder) override;
        void RescanModelsNow() override { RescanModels(false, true); }
        srup_app::ModelFile const* Selected() const override { return SelectedModel(); }
        void SetModelsListener(std::function<void(bool)> listener) override { m_modelsListener = std::move(listener); }

    private:
        void SetupWindow();
        void SetTaskbarIdentity(bool set);
        void SetWindowIcon(UINT dpi = 0);
        void OpenCommandLineFiles();
        void StartForwarding(); // the window other starts of this copy hand their files to (SingleInstance.h)
        static LRESULT CALLBACK ForwardProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp);
        void RestorePlacement();
        void RememberPlacement();
        void ApplyTheme(srup_app::Theme theme);
        void LoadOptionsToUi();
        void SyncValueControls();
        void ComputePaneMinimum();
        void ApplyPaneWidth();
        double PaneMaximum();
        void SetPaneWidth(double requested);
        void UpdateScaleButtons();
        void UpdateResizeUi();
        void RefreshModelList();
        // The engine and the models (MainWindow.Engine.cpp).
        enum class ModelState { NoEngine, Scanning, NotLoaded, Loading, Loaded, Failed, Ejecting, Ejected };
        void StartEngine();
        void OnEngineApiLoaded(std::shared_ptr<srup_app::EngineApi> api, srup_app::ApiLoad result, std::wstring detail);
        void RescanModels(bool loadAfter, bool quiet = false);
        void OnModelsScanned(srup_app::ModelCatalog catalog, bool loadAfter);
        srup_app::ModelFile const* SelectedModel() const;
        void CheckScaleForModel();
        void LoadSelectedModel(std::function<void(bool)> then = {});
        bool LoadsByItself() const;
        void LoadForFiles();
        void OnModelLoaded(uint64_t request, srup_app::EngineError const& e, std::wstring const& model, std::wstring const& vae, bool bf16);
        void OnModelReady() { RequestPreview(); }
        void RefreshModelMemory();
        void RefreshGpus();
        srup_app::GpuChoice ChosenGpus() const;
        std::wstring CardName(int32_t device) const;
        std::wstring CardList(std::vector<int32_t> const& devices) const;
        std::wstring LoadedStatusText() const;
        void UpdateModelUi();
        void UpdateModelStatus();
        void UpdateEjectUi();
        // The drop-down's commands, the banner's actions, downloads (MainWindow.Models.cpp).
        bool RebuildModelCombo(); // false when the list is unchanged
        void RunModelCommand(std::wstring const& tag);
        void ChooseModelsFolder();
        void ChooseVaeFolder();
        std::wstring VaeTarget() const;
        std::wstring ColorizeFolder() const;
        // The VAE the model loads with: TAEF1 when Settings > Engine asks for it and it is in the list, else the VAE.
        srup_app::ModelFile const& ActiveVae() const;
        void OnDownloadChanged(srup_app::Downloader::Status const& s, bool removed);
        void ReportDownloadFailure(srup_app::Downloader::Status const& s);
        void UpdateDownloadUi();
        void UpdateBannerActions(bool noModel, bool folderMissing);
        void NotifyModelsListener(bool catalogChanged);
        // The upscalers offered for download now: not installed and not under way, in catalogue order.
        std::vector<srup_app::DownloadFile const*> OfferedUpscalers(bool firstRunOnly) const;

        // Upscaling (MainWindow.Run.cpp).
        // The job of a file being made anew, of its input with the tones recovered (HealJob), and who waits for it.
        struct Healing
        {
            std::shared_ptr<srup_app::EngineJob> job; // the one it replaces
            std::vector<std::function<void(srup_app::EngineError const&)>> waiters;
        };
        // One upscale of a file: the job with its tiles, and what was made of its input and its result.
        // An adapter's colour step (MainWindow.Color.cpp) as far as it has come: one that was stopped goes on from there.
        struct ColorPart
        {
            uint64_t id = 0;             // a number of its own
            int32_t done = 0, total = 0; // steps: the pass over the whole picture, then the tiles
            std::shared_ptr<srup_app::Engine::LiveChroma> live; // the colours so far, for the viewer
            std::shared_ptr<srup_adapter_progress> progress;    // the same for the engine
        };
        struct Version
        {
            srup_app::EngineImage input;               // after the pre-resize; the photo's own tones, whatever Recover tones does
            std::shared_ptr<srup_app::EngineJob> job;  // the tiles
            // 16x (TwoPasses.h): the first pass, the same job as 4x has; `job` is the second then, only planned until the first
            // has every tile (FirstWaits). Null otherwise.
            std::shared_ptr<srup_app::EngineJob> first;
            std::shared_ptr<srup_app::ImagePyramid const> firstView; // its result, shown where the second pass has no tile yet
            bool secondFailed = false;                               // the second job could not be made: not again by itself
            // Recover tones comes before the upscale. The job is made for the adapter `toneId` ("": none); until that has made
            // its pass, `toned` is empty, and the job says only which tiles there will be: none is computed (JobWaits). Then
            // HealJob makes the job anew, of `input` with `toned` laid on as far as `options` say.
            std::string toneId;
            srup_app::Engine::Fields toned;
            // The job is of the black-and-white copy of the photo (healed, with Recover tones), for a guided colorizer: its result
            // is never to be had without that one's colours. `options` say for which adapter it was made; any of its kind will do.
            bool greyed = false;
            // The job is of the photo painted (MainWindow.Paint.cpp) by the adapter `paintId` ("": not); as with the tones, `painted` is
            // empty until that has made its pass.
            std::string paintId;
            srup_app::Engine::Fields painted;
            std::wstring key;                          // JobKey() the job was made for
            int64_t seed = 0;                          // the seed used
            srup_app::UpscaleOptions options;          // the options the job was made with (its pre-resize goes into the record)
            // Auto (training buckets): what the decoded source gave.
            bool automatic = false;
            srup_app::PixelSize sourceSize;
            srup_app::InputPlan plan;
            srup_app::BwMeasure bw;
            srup_app::PictureMeasures measures;
            // Restore colors: every colour model's estimate of `input` (ColorRestore.h); made with the job when the
            // mode is not Never, otherwise when the mode is turned on.
            srup_app::ColorEstimates colors;
            // Colorize (Colorize.h): the chroma of `input` by each colorizer used on it (the selected one's made with the
            // job, another's when it is chosen), and the black-and-white measure Auto weighs (negative: not measured).
            // A colour adapter's is of the finished upscale (MainWindow.Color.cpp). By ColorKey: with Recover tones on they are
            // other colours.
            srup_app::ChromaMaps chroma;
            std::map<std::string, std::shared_ptr<ColorPart>> parts; // of the steps not finished, by ColorKey
            double bwResidue = -1;
            std::optional<bool> colourless; // the measure's word for the signals (Grey.h); not measured until one asks
            // For the viewer only, before a colour adapter's own colours are there: its first pass on `input`, stretched
            // over the picture. Never in a result: they run over the borders of things. `overlayInput` is the input
            // they belong to.
            srup_app::ChromaMaps overlay;
            srup_app::EngineImage overlayInput; // and `fields`
            std::string colorDeclined; // the colours (ColorKey) whose step was cancelled or failed: not started by itself again
            // What the passes of a tone and a restoration adapter on `input` gave, by Pass::key (MainWindow.Color.cpp): small,
            // and kept, with `overlayInput`, through every change that leaves the input as it is.
            std::map<std::string, srup_app::Engine::Fields> fields;
            std::set<std::string> passDeclined; // the passes that were cancelled or failed: not started by themselves again
            bool rented = false; // its tiles came from a rented GPU: all of them. The engine does not go on with them here
            // The colour choice (ColorSetting) that was left out of such a result, else empty. As long as it is the choice of the
            // settings, OptionsFor says Never for this picture: the viewer shows what the file has.
            std::string colorLeftOut;
            srup_app::GpuSteps leftOut; // the steps that were left out of it: `options` are without them
            // Skin tones: what is known of the skin in the job's picture, and the step on screen (MainWindow.Skin.cpp).
            std::shared_ptr<srup_app::SkinOfPicture> skin;
            srup_app::SkinStep skinStep;
        };
        struct HeldRaw;
        struct ItemWork : Version // the version of the settings as they are, or were when it was made (`key`)
        {
            std::shared_ptr<HeldRaw> held; // a paid result that this PC had no memory to import: Upscale tries it again
            std::vector<Version> kept;    // earlier ones of the picture shown, the oldest first (MainWindow.Versions.cpp)
            srup_app::EngineImage source; // the file as the engine read it (hash, metadata)
            std::shared_ptr<Healing> healing;
            std::shared_ptr<Healing> second; // 16x: the second pass's job being made, of the first's result
            bool preparing = false;
            std::wstring preparingKey;
            std::vector<std::function<void(bool)>> waiters;
            std::wstring error;
            bool skipped = false; // in Auto (training buckets), too small: there is no job
            bool colorPredicting = false;
            bool colorizing = false;
            std::string overlayAsked;    // the adapter whose overlay was asked for (once: not again after a failure)
            bool overlayPending = false; // not there yet: until then the viewer keeps the colours it shows
            srup_app::EngineError passFailed; // in a run: why this file gets no result
            bool colorizeFailed = false; // the colorizer could not run for the last result written: it has no new colours
            bool skinMaking = false;     // a step is being made
            bool skinFailed = false;     // of the last result written: its skin could not be looked for
        };
        // What PrepareJob gives Colorize: the measure and, when a colorizer is selected, its chroma. And the adapter of Recover
        // tones the job is made for, and whether a guided colorizer is to colour it.
        struct ColorizePrepared
        {
            double residue = -1;
            std::optional<bool> colourless; // of the same measure, when it is of the input
            srup_app::ChromaMaps chroma;
            std::string toneId;
            bool greyed = false; // it is of the black-and-white copy
            std::string paintId; // it is to be painted by this one
        };
        // What PrepareJob learns of a picture in Auto (training buckets), on its worker thread.
        struct AutoPrepared
        {
            bool skipped = false;
            srup_app::PixelSize sourceSize;
            srup_app::InputPlan plan;
            srup_app::BwMeasure bw;
            srup_app::PictureMeasures measures;
        };
        // What PreparePicture makes of a picture. `job` is null when it was not asked for, or cannot be: `error`, or `automatic`, says why.
        struct Prepared
        {
            srup_app::EngineImage source, input;
            std::shared_ptr<srup_app::EngineJob> job, first; // `first`: 16x only, and `job` is the second pass's, planned
            srup_job_settings js{}; // the scale and the timestep are the picture's own
            srup_app::EngineError error;
            std::shared_ptr<AutoPrepared> automatic;
            std::shared_ptr<srup_app::ColorEstimates> colors;
            std::shared_ptr<ColorizePrepared> colorize;
        };
        struct StillRequest;
        // All that PreparePicture needs: it reads no settings.
        struct PrepareRequest
        {
            bool withJob = true; // false: only what a job would be made of, the colours included
            std::wstring path;
            srup_app::EngineImage source; // null: read from `path`
            srup_job_settings js{};
            srup_app::UpscaleOptions options;
            std::shared_ptr<srup_app::ColorModels const> colorModels; // null: no estimates
            int32_t colorThreads = 0;
            std::shared_ptr<srup_app::Colorizers> colorizers;
            std::string colorizeId;
            int32_t colorizeDevice = -1;
            std::string toneId;
            bool guided = false; // a guided colorizer is chosen: the job is of the black-and-white copy where it is to colour it
            // Colours before the upscale: the adapter that paints it ("": none), and the one its tiles run with then.
            std::string paintId;
            bool paintsGreyOnly = false;
            std::optional<srup_adapter_info> tiles;
            std::shared_ptr<StillRequest> still;
            std::wstring videoStillFailed; // for a video's still only: what to say when it cannot be made
            std::shared_ptr<srup_app::TileChooser const> chooser; // null: the tiles are those of `js`
        };
        std::wstring JobKey() const { return JobKey(m_current); }
        std::wstring JobKey(uint64_t id) const; // id: the file it is for (a video's still has its frame in it)
        std::wstring JobKey(uint64_t id, srup_app::UpscaleOptions const& o) const;
        // 16x: whether a file is made in two passes with the settings as they are, and the options that say so (off for a
        // video and in Auto).
        srup_app::UpscaleOptions StillOptions(uint64_t id) const;
        bool Twice(uint64_t id) const { return StillOptions(id).twice; }
        static bool FirstWaits(Version const& v) { return v.first && v.job && v.job->IsPlanned(); }
        // The job whose result a colour adapter colours, and the one made of the picture itself: of 16x the first pass.
        static std::shared_ptr<srup_app::EngineJob> const& FirstJob(Version const& v) { return v.first ? v.first : v.job; }
        static int32_t TileCount(Version const& v) { return v.job->Grid().tile_count + (v.first ? v.first->Grid().tile_count : 0); }
        static int32_t TilesHeld(Version const& v) { return v.job->TilesDone() + (v.first ? v.first->TilesDone() : 0); }
        void MakeSecond(uint64_t id, std::function<void(srup_app::EngineError const&)> then = {});
        void OnSecondMade(uint64_t id, std::shared_ptr<Healing> const& making, std::shared_ptr<srup_app::EngineJob> const& job,
                          std::shared_ptr<srup_app::ImagePyramid const> const& view, srup_app::EngineError const& e);
        void PreviewFirst(uint64_t id);
        void RunPreview(uint64_t id, std::shared_ptr<srup_app::EngineJob> job, std::vector<int32_t> wanted);
        bool RoomForSecond(uint64_t id);
        bool FitsFileType(uint64_t id);
        void RefuseItem(uint64_t id, winrt::hstring const& why);
        std::vector<int32_t> TilesNearView(uint64_t id, srup_app::EngineJob const& job, int32_t of) const; // `of`: output pixels to one of the job's
        srup_attention JobAttention() const;
        srup_job_settings JobSettingsNow() const;
        static Prepared PreparePicture(PrepareRequest request); // any thread; blocking
        void PrepareJob(uint64_t id, std::function<void(bool)> then);
        void OnJobPrepared(uint64_t id, std::wstring const& key, srup_app::UpscaleOptions const& options, Prepared const& made);
        void TakePrepared(ItemWork& w, uint64_t id, std::wstring const& key, srup_app::UpscaleOptions const& options, Prepared const& p);

        // Upscaling pictures on a rented GPU (MainWindow.Remote.cpp). The controller is RemoteRun; here is what the window
        // knows of the run, on the UI thread only.
        bool PictureRun() const { return m_running || m_remoteRunning; }
        bool OtherRun() const { return m_videoRunning || m_remoteRunning; }
        bool SixteenHere();
        struct RemoteSetup;
        bool TilesHere(RemoteSetup const& setup);
        struct RemoteSetup // the settings of a click or of an add, all read at once
        {
            srup_app::UpscaleOptions options; // as the user has them, but for `skinLeftOut`
            srup_app::GpuSteps steps;         // of them: what they need this PC's card for
            bool skinLeftOut = false;         // Skin tones was on, and is off in `options`: the results come here, and no card is here for it
            srup_job_settings js{};
            srup_app::PictureChoices choices{};
            std::wstring model;               // file, VAE, its precision, INT8 path: what the machine's model stands for
            std::optional<srup_app::RemoteModel> remoteModel; // the selected one, when it is one of those a machine can load
            bool anyModel = false;            // one is selected here
            bool taef1 = false, int8Fused = true;
            srup_app::VaePrecision vaePrecision = srup_app::VaePrecision::Fp16;
            srup_app::VastLimits limits;
            bool saveAutomatically = true;
            std::shared_ptr<srup_app::ColorModels const> colorModels; // null: Restore colors is off
            int32_t colorThreads = 0;
            struct Picture
            {
                std::wstring path, key; // JobKey(id)
                bool pasted = false;
            };
            std::map<uint64_t, Picture> pictures;
        };
        struct RemoteStash // filled by `pixels`, on a thread of the session. Without a job
        {
            std::mutex mutex;
            Prepared made;
        };
        struct RemoteItem // one picture of the run
        {
            enum class Stage { Waiting, Uploading, Queued, Running, Downloading, Importing };
            std::wstring key;
            srup_app::UpscaleOptions options; // of its RemoteSetup, without the steps left out
            srup_app::GpuSteps without;       // those
            std::string colorLeftOut;         // Version::colorLeftOut
            srup_app::PlannedPicture plan;
            std::shared_ptr<RemoteStash> stash;
            Stage stage = Stage::Waiting;
            int64_t done = 0, total = 0;
            struct Owed // the answer to its ticket that there was no memory to give
            {
                srup_app::RunTicket ticket;
                bool saved = false, onDisk = false;
            };
            std::optional<Owed> owed;
        };
        struct HeldRaw // a result as it came, with all that its import needs: no settings are read for it, however late it is
        {
            srup_app::RemoteResult result;
            std::shared_ptr<RemoteStash> stash; // of the run; null once `made` is taken from it
            Prepared made;                      // without a job
            std::wstring key;                   // these four as in RemoteItem
            srup_app::UpscaleOptions options;
            srup_app::GpuSteps without;
            std::string colorLeftOut;
            void TakeMade();
        };
        // A result to save. Without `held`: one whose job is in m_work and is only written. With an empty ticket it is there since
        // before, else it has just come.
        struct RemoteDone
        {
            uint64_t id = 0;
            srup_app::RunTicket ticket;
            std::shared_ptr<HeldRaw> held;
            srup_app::UpscaleOptions options; // these three: what it is saved with
            srup_app::GpuSteps without;
            std::string colorLeftOut;
            std::wstring savedAs; // of one held: the JobKey with the choice of colours of the click (TakeColorChoice). Empty: its own
        };
        // The import under way. Its thread writes here and sets `ready` last, so that nothing is lost when it cannot tell the window.
        struct ImportBox
        {
            std::shared_ptr<HeldRaw> held; // given up by the thread before `ready`
            std::shared_ptr<srup_app::EngineJob> job;
            srup_app::EngineError error;
            std::atomic<bool> ready{false};
            bool noThread = false; // it has not begun; known when ImportInBackground returns
        };
        // What the user has answered when a paid result would be replaced (AskToReplace): the run starts again from the top with it.
        struct RunAnswer
        {
            bool given = false;
            srup_app::PaidKeys replace;  // these results may go
            std::vector<uint64_t> again; // the pictures asked about: upscaled whatever their state is by now
            std::set<uint64_t> treeDone; // PlanTreeCopyRun's `done`
        };
        struct PlannedItem
        {
            srup_app::PlannedPicture picture;
            std::shared_ptr<AutoPrepared> automatic; // of one that is too small
        };
        struct RemoteBatch // pictures added during the run, to be planned
        {
            std::shared_ptr<RemoteSetup const> setup;
            std::vector<uint64_t> ids;
        };
        struct RemoteDialog; // the confirmation while it is open
        static std::string ColorSetting(srup_app::UpscaleOptions const& o);
        void SetupRemote();
        void LookForRealRental();
        void EnsureRemote();
        void LookForLeftovers();
        void OnRemoteTick();
        void OnRemoteEvents();
        void OnRemoteEvent(srup_app::RunEvent&& e);
        std::shared_ptr<RemoteSetup const> ReadRemoteSetup(std::vector<uint64_t> const& ids);
        static PlannedItem PlanRemotePicture(RemoteSetup const& setup, uint64_t id, std::wstring const& path); // any thread; blocking
        // Plans the pictures of `ids` in the background. Both functions are called on the UI thread, unless `stop` is set, the
        // window closes or the controller is gone.
        void PlanRemotePictures(std::shared_ptr<RemoteSetup const> setup, std::vector<uint64_t> const& ids, std::shared_ptr<std::atomic<bool>> stop,
                                std::function<void(size_t)> progress, std::function<void(std::vector<PlannedItem> const&)> planned);
        Microsoft::UI::Xaml::Controls::ContentDialog MakeRemoteDialog(winrt::hstring const& title, winrt::hstring const& text);
        winrt::fire_and_forget StartRemoteRun(std::vector<uint64_t> ids, std::wstring notice, srup_app::PaidKeys replace);
        std::shared_ptr<RemoteDialog> OpenRemoteDialog(std::shared_ptr<RemoteSetup const> setup, std::vector<uint64_t> const& ids);
        void SearchForDialog();
        void OnRemoteQuote(srup_app::RunEvent&& e);
        void UpdateRemoteDialog();
        void BeginRemoteRun(RemoteDialog const& asked, RemoteSetup const& setup, std::wstring const& notice, srup_app::PaidKeys const& replace);
        srup_app::RunPicture MakeRunPicture(srup_app::PlannedPicture const& plan, RemoteSetup const& setup, RemoteItem& item);
        void RefusePictures(std::vector<PlannedItem> const& plans, RemoteSetup const& setup);
        void JoinRemote(std::vector<uint64_t> const& added);
        void PlanNextBatch();
        void OnBatchPlanned(RemoteSetup const& setup, std::vector<PlannedItem> const& plans);
        bool RemoteLetsGo(uint64_t id); // for Remove and Clear: false when the row has to stay
        void ForgetRemoteItem(uint64_t id, bool cancelled); // cancelled: it was never of the run
        void NextRemoteResult();
        static winrt::fire_and_forget ImportInBackground(Microsoft::UI::Dispatching::DispatcherQueue dispatcher, std::shared_ptr<ImportBox> box,
                                                         Microsoft::UI::Dispatching::DispatcherQueueHandler over);
        // None of these throws, down to OnRemoteWritten: each result comes to its end, and the next one is taken.
        void OnRemoteImported();
        void RemoteNotImported(RemoteDone failed, srup_app::EngineError const& error);
        void AnswerRemote(uint64_t id, srup_app::RunTicket ticket, bool saved, bool onDisk);
        void WriteRemoteResult();
        void OnRemoteWritten(uint64_t id, srup_app::EngineError const& e, bool onDisk = true); // without `onDisk` it is only in memory
        void RemoteNotSaved();
        void SaveKept(std::vector<uint64_t>& ids);
        void TakeColorChoice(uint64_t id);
        // Paid results that are not saved, as jobs or as they came. HeldPaid does not go by the picture's state for the latter.
        bool HeldPaid(uint64_t id = 0) const; // 0: of any picture
        std::wstring const* PaidKey(uint64_t id) const; // null: it has none
        bool SameSettings(uint64_t id, std::wstring const& key) const; // but for the choice of colours
        bool PaidStands(uint64_t id) const;
        bool RemoteQueued(uint64_t id) const; // its result is being saved, or waits for that
        void DropPaid(uint64_t id);
        size_t HeldResults() const;
        void RemoteHeldChanged();
        srup_app::PaidKeys PaidOfOtherSettings(std::vector<uint64_t> const& ids) const;
        winrt::fire_and_forget AskToReplace(srup_app::PaidKeys paid, RunAnswer answer, std::wstring notice);
        void SavePaidFirst(srup_app::PaidKeys const& paid, RunAnswer answer);
        void PostSaveFirst();
        void OnSaveFirst();
        std::vector<uint64_t> PaidToRemove(std::vector<uint64_t> const& ids) const;
        winrt::fire_and_forget AskToRemove(std::vector<uint64_t> ids, bool clear);
        bool UnsavedRented(uint64_t id = 0) const; // a paid result that is only in memory (0: of any picture)
        bool HoldsRented(uint64_t id) const;       // the same, or it is being written: its job is not given up
        bool AnyRentedKept() const;                // the same, of any picture: the queue is added to, not replaced
        static std::wstring GpuStepsText(srup_app::GpuSteps steps);
        void StopRemoteRun();
        void FinishRemoteRun();
        void UpdateRemoteUi();
        void UpdateRemoteStatus(srup_app::RunState const& state);
        void SetRemoteStatus(std::wstring const& text, std::wstring const& tip);
        void ClearRemoteStatus();
        void UpdateRentBar(srup_app::RunState const& state);
        winrt::fire_and_forget AskToForget(int64_t id, std::string label); // `id` 0: not known
        void PaceRemoteTimer(srup_app::RunState const& state);
        void StartRemoteTimer(bool often);
        void ShowStartNote(std::wstring text, bool crash);
        void ShowProblem(std::wstring const& text, Microsoft::UI::Xaml::Controls::InfoBarSeverity severity, srup_app::RunProblem const& problem);
        void OpenRemoteSettings() { OpenSettings(false, false, {}, true); }
        void RequestClose(Microsoft::UI::Windowing::AppWindowClosingEventArgs const& args);
        srup_app::CloseFacts RemoteCloseFacts() const;
        void RemoteCloseChanged();
        void TakeCloseStep(srup_app::CloseStep step);
        winrt::fire_and_forget AskOnClose(srup_app::CloseStep question);
        void HideCloseQuestion();

        // Restore colors: the colour models of res\color\ (loaded on the CPU once the engine is there), the group's
        // controls, the estimate of a prepared file made in the background when it is missing, and the operations
        // after the model for one file (its colour transform included).
        void LoadColorModels();
        void UpdateColorUi();
        void UpdateToneUi(); // Recover tones: its controls, and why they are off
        void OnToneStrengthChanged(); // Highlights or Shadows: other tiles, a moment after the last change
        void OnColorStepsChanged(); // another choice in Recover tones or Restore colors
        void EnsureColorEstimate(uint64_t id);
        void EstimateColors(uint64_t id); // the colour models' part of it
        // The estimate of `w`'s input by the selected colour model, or nullptr (also when a colorizer is selected).
        srup_app::ColorEstimate const* SelectedColor(ItemWork const& w) const;
        // Colorize: the selected colorizer's id ("" when the selection is a colour restoration model), the card it runs
        // on (-1: none, the control is off), and whether `w` has what the selection needs (estimate or chroma).
        std::string SelectedColorizer() const;
        int32_t ColorizeDevice() const;
        // The colour adapters (MainWindow.Color.cpp). Missing: the chosen id is not installed; the colour step is off
        // and the id is kept, never replaced by another model. Adapter: one that colours; Restorer: one that restores faded
        // colours, beside the small models. Painter: one that paints the photo before its upscale (MainWindow.Paint.cpp).
        enum class ColorKind { None, Model, Colorizer, Adapter, Restorer, Painter, Missing };
        ColorKind SelectedColorKind() const;
        ColorKind ColorKindOf(std::string const& id) const;
        srup_app::Adapters::Entry const* SelectedAdapter() const; // the one in use, or nullptr
        srup_app::Adapters::Entry const* SelectedRestorer() const; // the same for a restoration adapter
        bool AdaptersRun() const;                                 // the 4B model and a card are there for one
        // Recover tones: the adapter the settings mean (nullptr: not installed), and the one in use (on, not 0 and 0, and it
        // runs).
        srup_app::Adapters::Entry const* InstalledTone() const;
        srup_app::DownloadFile const* LaterTone() const; // the page's latest, when it is later than the one here
        // Colours before the upscale (MainWindow.Paint.cpp).
        srup_app::Adapters::Entry const* PainterIn(srup_app::UpscaleOptions const& o) const; // the one that `o` mean, when it can run
        srup_app::Adapters::Entry const* PaintPass(uint64_t id);
        srup_app::Adapters::Entry const* TileAdapter() const; // the one for the tiles of a painted photo, or nullptr
        std::wstring TileAdapterFile(srup_app::EngineJob const& job) const;
        static bool Painted(Version const& v) { return v.job && !v.paintId.empty(); }
        bool PaintedFromGrey(ItemWork& w);
        bool PaintSeesGrey(ItemWork& w, srup_adapter_info const& painter);
        void AddPaint(srup_app::ColorStep& color, ItemWork& w, srup_app::Engine::Fields const& paint, srup_app::ChromaMap const& overlay, srup_app::UpscaleOptions const& o);
        std::wstring SignalFolder() const;
        std::wstring StyleFolder() const;
        void RenewColorChoice(); // once: a choice of an earlier version
        static std::wstring EarlierMethodName(std::string id);
        void OnToneChanged();
        // The colour adapter of a file: the one selected. A file whose job is greyed keeps one of that kind when something else
        // is chosen during its run (OptionsFor). And the guided colorizer that `o` mean, when it can run.
        srup_app::Adapters::Entry const* AdapterFor(uint64_t id);
        srup_app::Adapters::Entry const* GuidedIn(srup_app::UpscaleOptions const& o) const;
        double AdapterWeight(srup_app::UpscaleOptions const& o, srup_app::Adapters::Entry const& adapter, ItemWork& w);
        srup_app::Adapters::Entry const* GuidedPass(uint64_t id);
        void ReleaseColorizer();
        // Skin tones (MainWindow.Skin.cpp)
        void LoadSkinFinder();
        void ReleaseSkinFinder();
        srup_app::SkinWork SkinFor(uint64_t id);
        srup_app::SkinStep SkinShown(uint64_t id, srup_app::PostOptions const& post);
        void UpdateSkinNote();
        srup_app::Adapters::Entry const* ToneAdapter() const;
        // The passes that tone and restoration adapters make on a file's input, the first steps of the file, in their order:
        // its tones, then its faded colours, those of the photo with its tones recovered; or a guided colorizer's first pass.
        // `now`: what Auto weighs is made here if it is missing.
        struct Pass
        {
            srup_app::Adapters::Entry const* adapter = nullptr;
            std::string key; // of ItemWork::fields: the id for a tone adapter, ColorKey's for another
        };
        double RestoredWeight(srup_app::UpscaleOptions const& o, ItemWork& w, bool now); // negative: not known yet
        srup_app::Adapters::Entry const* TonePass(uint64_t id);
        // For its tones, or its paint, or to be made again with other tiles (EngineJob::PlanStands): no tiles before. And
        // whether the passes for the first two have been made.
        static bool InputWaits(ItemWork const& w) { return (!w.toneId.empty() && !w.toned) || (!w.paintId.empty() && !w.painted); }
        static bool JobWaits(ItemWork const& w) { return w.job && (InputWaits(w) || !FirstJob(w)->PlanStands()); }
        bool InputsReady(uint64_t id, ItemWork const& w);
        // Sees to it that the job of `id` is of the photo with its tones recovered, and has the tiles it is to have: the pass, if
        // it is still to be made, then HealJob, the job made anew on a worker thread. `then` runs on the UI thread.
        void WithTones(uint64_t id, std::function<void(srup_app::EngineError const&)> then, bool ofRun = false);
        void HealJob(uint64_t id, std::function<void(srup_app::EngineError const&)> then = {});
        void OnJobHealed(uint64_t id, std::shared_ptr<Healing> const& healing, std::shared_ptr<srup_app::EngineJob> const& job,
                         srup_app::Engine::Fields const& fields, srup_app::Engine::Fields const& paint, srup_app::EngineError const& e);
        srup_app::Adapters::Entry const* RestorePass(uint64_t id, bool now = false);
        std::vector<Pass> PassesFor(uint64_t id, bool now = false);
        bool NeedsPass(uint64_t id);
        int32_t PassSteps(uint64_t id);
        std::string ColorKey(uint64_t id, std::string const& adapter); // of ItemWork::chroma, parts, overlay and fields
        srup_app::Engine::PendingFields FieldsToCome(uint64_t id, std::string const& key);
        void EnsurePasses(uint64_t id); // the picture shown: by themselves, before its tiles
        // `tones`: `then` runs once the first of them, the tones, is there, whatever comes of the other.
        void StartPasses(uint64_t id, std::function<void(srup_app::EngineError const&)> then, bool ofRun = false, bool tones = false);
        void AddPass(srup_app::ColorStep& color, Pass const& pass, srup_app::Engine::Fields const& fields, srup_app::UpscaleOptions const& o,
                     double weight) const;
        std::wstring MissingColorName(std::string const& id) const;
        std::wstring AdapterFolder() const;
        double BwResidue(ItemWork& w);
        struct ColorRun
        {
            uint64_t item = 0, request = 0;
            bool pass = false;           // the pass of a tone or restoration adapter or a guided colorizer's first, not a colour step
            srup_app::Engine::PendingFields fields; // a pass: what it will give
            std::string adapter;
            std::string key;             // what it gives is kept under: a colour step's ColorKey, a Pass::key
            std::shared_ptr<srup_app::EngineJob> job;
            int32_t done = 0, total = 0; // steps: the pass over the whole picture, then the tiles
            bool ofRun = false;          // the last step of a file of the run
            std::shared_ptr<ColorPart> part; // of the picture shown
            std::vector<std::function<void(srup_app::EngineError const&)>> waiters;
        };
        std::vector<std::shared_ptr<ColorRun>> m_colorings; // in the order the engine takes them
        bool NeedsColoring(uint64_t id);
        int32_t ColorSteps(uint64_t id, srup_grid const* planned = nullptr);
        int32_t ColorStepsDone(uint64_t id, int32_t steps);
        ColorRun const* ColoringOf(uint64_t id) const; // its colour step under way
        ColorPart const* ShownPart(uint64_t id, ItemWork const& w); // the colours so far, for the viewer
        ColorRun const* PassOf(uint64_t id, std::string const& key = {}) const; // its pass under way: the first, or that one
        void OnPassDone(std::shared_ptr<ColorRun> const& run, srup_app::EngineError const& e, srup_app::Engine::Fields const& fields);
        bool StepWanted(ColorRun const& c); // by the settings as they are now
        bool ColoringWaited() const; // a Save as, a Copy or the run waits for one
        void StartColoring(uint64_t id, std::function<void(srup_app::EngineError const&)> then, bool ofRun = false);
        void OnColored(std::shared_ptr<ColorRun> const& run, srup_app::EngineError const& e, srup_app::ChromaMap const& chroma);
        void OnColoredLate(std::shared_ptr<ColorRun> const& run, srup_app::EngineError const& e, srup_app::ChromaMap const& chroma);
        void StopColoring(std::function<bool(ColorRun const&)> const& which);
        void StopColoring();
        void StopColoringOf(uint64_t id);
        void CancelColoring();
        void ColorShown();
        // The colours to come of the picture shown, for the viewer (MainWindow.Color.cpp): the overlay is made when it is
        // missing, before the tiles, and what the viewer has of the colours so far: ColorStep::chroma and guard.
        void EnsureOverlay(uint64_t id);
        bool ColorsToCome(uint64_t id, ItemWork& w); // the adapter's step is still ahead of this file
        bool PreviewColors(uint64_t id, ItemWork const& w, srup_app::ColorStep& color);
        std::wstring ColorState(uint64_t id, ItemWork const& w); // for the viewer's signature
        void SyncAfterSource();
        void OnColorsChanged(srup_rect changed);
        void WithColors(uint64_t id, std::function<void(srup_app::EngineError const&)> then);
        void UpdateColoringUi();
        winrt::hstring ColoringText(ColorRun const& c, std::wstring const& name, std::wstring const& left = {}) const;
        winrt::hstring ColoringErrorText(srup_app::EngineError const& e) const;
        bool ColorReady(uint64_t id, ItemWork const& w);
        srup_app::PostOptions PostFor(uint64_t id, bool wait = false); // wait: an estimate still missing is made now, but for Skin tones (SkinFor)
        srup_app::PostOptions PostBeforeSkin(uint64_t id, bool wait);
        // The options for one file: the settings', or for a video only what its job applies (VideoFrameOptions). A file whose job
        // is greyed keeps its colorizer (AdapterFor).
        srup_app::UpscaleOptions OptionsFor(uint64_t id);
        // The tiles a file of this size will take with the current settings (0 when unknown or skipped).
        bool IsVideo(uint64_t id) const; // a file of the list
        int32_t PlannedTiles(srup_app::PixelSize source) const;
        srup_tiling TilingFor(srup_app::PixelSize input, int32_t scale, bool video) const;
        bool TilesInstead(uint64_t id, srup_app::EngineError const& e); // true: it is to be run again
        static void NoteTilesInstead(std::string const& text);
        // The grid of the shown file: its job's when there is one for the current settings, else the planned one.
        // `first`: that of 16x's first pass, without tiles for another scale.
        bool CurrentGrid(srup_grid& grid, srup_grid* first = nullptr) const;
        // Auto with a copy of the folder tree: a line in the copy's report (Report.h).
        void AppendReport(uint64_t id, char const* status, std::wstring const& note);
        static std::wstring AutoDetail(srup_app::InputPlan const& plan);
        void DropStaleJobs();
        void StartRun() { StartRun(RunAnswer()); }
        void StartRun(RunAnswer const& answer);
        void RunItemsWait(bool paid);
        // Copy of the folder tree: refuses a run that would write inside a source tree (false, message shown), marks
        // the files whose result is already there as done and those with a taken result name as not upscaled, and
        // leaves in `ids` the files to upscale. `done`: those that are done, also from before a question (they are no longer in
        // `ids`). `notice` gets what to tell about it.
        bool PlanTreeCopyRun(std::vector<uint64_t>& ids, std::wstring& notice, std::set<uint64_t>& done);
        std::wstring ResultPathFor(srup_app::QueueItem const& item, std::set<std::wstring>& reserved) const;
        void CopySidecarsLater(std::vector<std::pair<uint64_t, std::vector<std::wstring>>> work);
        void ReportSidecars(uint64_t id, srup_app::SidecarCopy const& copy);
        void PumpRun();
        void PrepareAhead(uint64_t id);
        void ReadRunSizes();
        bool InFlight(uint64_t id) const;
        void ReleaseWork(uint64_t id);
        void FreeUnseenWork();
        void RunItem(uint64_t id);
        void OnRunTile(uint64_t id, srup_tile_result const& t, bool fullRun);
        void OnRunDone(uint64_t id, uint64_t generation, srup_app::EngineError const& e);
        void CancelRun();
        void FinishRun(bool cancelled, bool stopped = false);
        std::wstring SecondsPerTileKey(int32_t scale) const; // scale: the job's (in Auto, each picture's own)
        double SecondsPerTile(int32_t scale) const;
        int32_t JobScale(uint64_t id) const;  // the scale of the file's job, else the one set
        double SecondsPerWrite() const;       // this session's average time to write a result, 0 before the first
        void UpdateRunProgress();
        bool UpdatePreviewProgress(); // true while a preview is under way
        void ShowProgress(int64_t done, int64_t total, bool counted = true); // the bar and the taskbar button
        void ClearProgress();
        winrt::hstring TilesText(std::wstring const& name, int32_t done, int32_t tiles, std::wstring const& left) const;
        void UpdateRunEstimate();
        void UpdateUpscaleUi();
        void RefreshRow(uint64_t id);
        ITaskbarList3* Taskbar();
        // True when its PNG is being written: OnResultWritten comes then. When it throws, nothing is written nor will be; so does
        // WriteResult.
        bool SaveResult(uint64_t id);
        static srup_app::EngineError CaughtError() noexcept; // in a catch: what was thrown
        // format: the file type to write (automatic saves: the one set in Settings; Save as: the one chosen).
        void WriteResult(uint64_t id, std::wstring const& path, srup_app::OutputFormat format, bool saveAs);
        void OnResultWritten(uint64_t id, uint64_t pendingId, std::wstring const& path, std::wstring const& key, srup_app::EngineError const& e, bool saveAs,
                             srup_app::SidecarCopy const& sidecars);
        void TakeWritten(uint64_t id, uint64_t pendingId, std::wstring const& path, std::wstring const& key, srup_app::EngineError const& e, bool saveAs,
                         srup_app::SidecarCopy const& sidecars); // OnResultWritten's
        bool CanSaveCurrent() const;
        void SyncAfter();
        // keepShown: the old side stays until the new patches cover it; recolor: first the instant answer from
        // m_afterPlain (PostRecolor), then the exact patches.
        void ResyncAfter(bool keepShown = false, bool recolor = false);
        void RefreshAfterStats(); // AdaIN: measured again when tiles have come since
        // The instant answer to other colours: the part in view, or with `all` the rest after it, band by band.
        void PostRecolor(bool all = false);
        void RecolorRows(uint32_t y0);
        void RecolorPart(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, std::function<void()> then = {});
        // The shown file once every tile is there: what the patches so far could not have is composed now.
        void ResyncComplete(uint64_t id);
        void ShowSavedResult(uint64_t id, std::wstring const& path);
        void ComposeAfter(uint64_t id, srup_rect changed);
        void ComposeAfter(uint64_t id, std::vector<srup_rect> changed); // several tiles at once
        void OnAfterPatch(uint64_t generation, srup_app::AfterPatch const& patch);
        void OnPostOptionsChanged(bool now = false); // now: a list's choice, not a slider being dragged
        void OnJobOptionsChanged();
        void RequestPreview();
        void StopPreview();
        void UpdatePreview();
        bool PreviewUnderWay() const;
        void HoldPreview();
        std::wstring PreviewView() const;
        size_t RoomForPreview(srup_grid const& g) const;
        int32_t TilesUnderView(std::vector<int32_t>* wanted, int32_t* done = nullptr);

        // A dropped upscaled picture (MainWindow.Restore.cpp).
        void OnResultDropped(DroppedResult d, bool append); // append: it joins a queue that has files, as in AddPaths
        void ApplyDroppedSettings(uint64_t id);
        void UndoRestore();
        void UseAsSource(uint64_t id);
        void ShowMessageActions(winrt::hstring const& text, Microsoft::UI::Xaml::Controls::InfoBarSeverity severity,
                                std::vector<std::pair<winrt::hstring, std::function<void()>>> actions);
        bool CurrentViewOnly() const;
        void ShowMessage(winrt::hstring const& text, Microsoft::UI::Xaml::Controls::InfoBarSeverity severity);
        void SaveSettingsOrSay();

        // Files and queue (milestone 2)
        // A drop or an Open replaces the queue when nothing runs; with `append` (files another start handed over) and
        // during a run the files join it.
        winrt::fire_and_forget AddPaths(std::vector<std::wstring> paths, bool append = false);
        void NextAdd(); // the next of m_addsWaiting
        winrt::fire_and_forget PasteFromClipboard();
        // Pictures through the clipboard (MainWindow.Clipboard.cpp).
        winrt::fire_and_forget CopyResult();
        winrt::fire_and_forget PastePicture(Windows::ApplicationModel::DataTransfer::DataPackageView content);
        static std::wstring PasteFolder();
        static void RemoveForgottenPastes();
        void RemovePastedFiles();
        uint32_t m_pasteCounter = 0;
        std::set<std::wstring> m_pastedPaths; // pictures pasted in this session, as files in PasteFolder()
        void ApplyPlan(srup_app::AddPlan&& plan, std::vector<std::wstring> const& paths, bool append);
        void RefreshQueueRows();
        void UpdateQueueSummary();
        void ShowItem(uint64_t id);
        void UpdateSizesText();
        void UpdateSeedUsed();
        // Whether the loaded engine has randomness a seed drives. The engine does not report it yet; this one has
        // none (owner, 2026-12-17), so Seed is hidden and the job's seed is a fixed value.
        static bool EngineStochastic() { return false; }
        uint64_t SelectedItemId();
        void RemoveItem(uint64_t id);
        void RemoveRow(uint64_t id);
        void ClearAll();
        size_t UnsavedHere() const; // results made on this PC that are only in memory
        winrt::fire_and_forget AskToClear();
        bool AgreedToLoseUnsaved(); // asks at the close of the window; true: nothing is lost, or it may be
        void FocusQueue();
        void ClearQueue(std::vector<uint64_t> const& agreed); // `agreed`: whose paid results may go
        winrt::hstring StateText(srup_app::QueueItem const& item) const;

        // Viewer (milestone 3)
        enum class ViewCursor { None, Arrow, Zoom, Open, Closed };
        void SetupViewer();
        void RequestRender();
        void RenderViewer();
        void OnViewerSizeChanged();
        void LoadViewerImage(uint64_t id);
        void OnViewerImageDecoded(uint64_t id, uint64_t generation, srup_app::DecodeResult result, std::shared_ptr<srup_app::ImagePyramid> pyramid);
        void UpdateViewerGeometry();
        void UpdateZoomUi();
        void SetViewerCursor(ViewCursor kind);
        void UpdateViewerCursor(Windows::Foundation::Point at);
        Windows::Foundation::Point ViewerPoint(Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const& e);
        // A picture is shown: a decoded file or a still of a video (m_image), or the player's frames.
        bool ViewerHasPicture() const { return m_image != nullptr || (m_renderer && m_renderer->Streaming()); }

        // The video player (MainWindow.Player.cpp): a video item's frames in the viewer, played where processed and
        // shown as stills elsewhere, a still's "after" side made through the picture path (m_work, RequestPreview).
        struct PlayerSources
        {
            std::shared_ptr<srup_app::FrameSource> before, after; // after: null when nothing is processed
            // A test output whose processed part grows (SRUP_PLAYER_TEST): from `growFrom` seconds at `growRate`
            // seconds of video per second, counted from `growStart` (steady seconds).
            std::shared_ptr<srup_app::TestSourceBase> grow;
            double growFrom = 0, growRate = 0, growStart = 0;
        };
        void OpenPlayer(uint64_t id);
        void ClosePlayer();
        void OnPlayerChanged();
        void ShowStream(srup_app::VideoPlayer::Pair const& pair);
        void ShowStill(srup_app::VideoFrame const& frame);
        void LeaveStill();
        void UpdatePlayerUi();
        void UpdateTimeline();
        void TogglePlay();
        void StepFrame(int direction);
        void SeekTo(double seconds);
        void StartPlayerTicks();
        void OnPlayerTick();
        void OnPlayerTimer();
        bool PlayerKeyDown(Windows::System::VirtualKey key, bool shift);
        void OpenPlayerTest();
        std::wstring PlayerTime(double seconds) const;

        // Video items in the queue (MainWindow.Video.cpp): read with the video backend when added, made one at a time
        // by a video job after the pictures; Pause keeps the job in memory, Stop (also on closing) leaves it to be
        // continued; an unfinished job comes back when its source is opened again (FindVideoJob).
        void SetupVideo();
        void StopVideosForClose();
        void ProbeVideos();
        void OnVideoProbed(uint64_t id, bool ok, srup_app::VideoFacts facts, std::string error, std::wstring const& jobFile,
                           srup_app::VideoJobInfo const& job);
        static std::wstring FindVideoJob(std::shared_ptr<srup_app::VideoBackend> const& backend, std::wstring const& source,
                                         std::wstring const& stem, srup_app::VideoJobInfo& info);
        void AttachVideoJob(srup_app::QueueItem& q, std::wstring const& jobFile, srup_app::VideoJobInfo const& info);
        void PlanVideoItem(srup_app::QueueItem& item);
        void RecheckVideoSizes();
        winrt::hstring VideoModeLabel(srup_app::VideoMode mode) const;
        std::wstring VaePrecisionLabel(std::string const& name) const;
        srup_app::VaePrecision CurrentVaePrecision() const;
        void SetVideoJobEncoding(srup_app::VideoItem& v, srup_app::VideoJobInfo const& info);
        void RefreshVideoSources(uint64_t id, bool reopen);
        winrt::hstring VideoStateText(srup_app::QueueItem const& item) const;
        bool AnyVideoToRun() const;
        void StartVideoRun(uint64_t prefer = 0, bool keepMessage = false);
        void RunNextVideo(uint64_t prefer);
        void OnVideoTimer();
        void FinishVideoRun(winrt::hstring const& status);
        void StopVideo();
        void ContinueVideo(uint64_t id);
        void CancelVideoJob(uint64_t id);
        winrt::fire_and_forget AskCancelVideoJob(uint64_t id);
        static uint64_t RowIdOf(Windows::Foundation::IInspectable const& sender);
        void OfferRewrite(std::wstring const& path);
        void RewriteVideo(std::wstring const& path);
        void UpdateVideoUi();

        HWND m_hwnd{nullptr};
        HWND m_forward{nullptr};                // message-only window that receives other starts' files
        bool m_commandLineOpened = false;       // the files of the command line were added: forwarded ones go straight in
        std::vector<std::vector<std::wstring>> m_forwardedEarly; // files handed over before that, by hand-over
        HICON m_iconSmall{nullptr};
        HICON m_iconBig{nullptr};
        Microsoft::UI::Windowing::AppWindow m_appWindow{nullptr};
        std::unique_ptr<srup_app::Engine> m_engine; // set once srupengine.dll has loaded
        std::unique_ptr<srup_app::SerialWorker> m_composer; // the viewer's "after" patches, in order
        std::shared_ptr<srup_app::ColorModels> m_colorModels; // Restore colors; set with the engine, then fixed
        std::shared_ptr<srup_app::Colorizers> m_colorizers;   // Colorize, in the same list; set with the engine
        std::shared_ptr<srup_app::SkinFinder> m_skinFinder;   // Skin tones; set with the engine
        std::shared_ptr<srup_app::Adapters> m_adapters;       // colour adapters, in the same list; set with the engine
        std::vector<std::string> m_colorModelIds;             // the Color model list's ids by index ("" for a heading, "?..." for a download)
        std::wstring m_colorListKey;                          // what the list holds now (UpdateColorUi)
        bool m_colorListOpen = false;                         // dropped down, or closed by the choice being handled
        std::string m_missingColor;                           // the last id set that is not installed: its row stays
        bool m_closing = false;
        std::shared_ptr<srup_app::IdentifyCache> m_identify = std::make_shared<srup_app::IdentifyCache>();
        srup_app::ModelCatalog m_catalog;
        bool m_scanPending = false;
        uint64_t m_scan = 0;      // the newest one: the result of one before it is dropped
        bool m_scanLoads = false; // it loads the model afterwards
        bool m_loadAfterScan = false; // "Upscale on" went back to this PC during the scan: the model loads after it
        std::unique_ptr<srup_app::Downloader> m_downloader; // made at the first download
        srup_app::PageView m_page;                          // the project's page of signals and styles
        std::shared_ptr<srup_app::ModelPage> m_pageReader;  // made when it is first asked for
        std::function<void(bool)> m_modelsListener;          // the open Settings dialog
        int32_t m_comboIndex = -1;                           // the model shown in the drop-down (commands never stay)
        bool m_comboOpen = false;                            // its list is open: a command runs on a click or Enter only
        std::vector<std::wstring> m_comboSignature;          // what the drop-down holds, to leave it alone when nothing changed
        struct DownloadRow
        {
            Microsoft::UI::Xaml::Controls::StackPanel panel{nullptr};
            Microsoft::UI::Xaml::Controls::TextBlock text{nullptr};
            Microsoft::UI::Xaml::Controls::ProgressBar bar{nullptr};
            Microsoft::UI::Xaml::Controls::HyperlinkButton pause{nullptr}, cancel{nullptr};
        };
        std::map<int, DownloadRow> m_downloadRows;
        std::wstring m_bannerActions; // the banner's buttons as built, to leave them alone when unchanged
        ModelState m_modelState = ModelState::Scanning;
        double m_loadProgress = 0;
        std::wstring m_loadedModel, m_loadedVae, m_loadingModel, m_loadingVae;
        bool m_loadedFused = true, m_loadingFused = true; // the INT8 path the model was loaded with
        srup_app::VaePrecision m_loadedVaePrecision = srup_app::VaePrecision::Fp16, m_loadingVaePrecision = srup_app::VaePrecision::Fp16;
        uint64_t m_loadRequest = 0;
        uint64_t m_modelVram = 0;                          // the model's memory on all its cards together
        std::vector<srup_app::DeviceMemory> m_modelDevices; // and on each card
        std::vector<srup_app::GpuInfo> m_gpus;              // the CUDA devices present (Gpus.h)
        std::vector<int32_t> m_loadedDevices, m_loadingDevices; // the cards the model is on, or being loaded on (CUDA indices)
        winrt::hstring m_gpuNote;                           // a chosen card that is gone, for the status line
        winrt::hstring m_modelProblem;
        winrt::hstring m_scaleNote;
        bool m_ejected = false;
        std::function<void(bool)> m_afterLoad; // waits for the model being loaded
        std::unordered_map<uint64_t, ItemWork> m_work;

        // Earlier versions of the picture shown, undo and redo (MainWindow.Versions.cpp).
        bool KeepsVersions(uint64_t id);
        bool SwitchVersion(uint64_t id);
        static bool Convert(Version& v, bool twice, std::wstring const& key); // 4x to 16x, or back
        void DropVersions();
        void NoteLostResults();
        void TrimVersions(uint64_t besides = 0);
        // The "after" side of a state of the settings, whole, as it was when the settings changed: shown again as it is.
        struct AfterSide
        {
            std::wstring signature, plainKey, sharpKey; // as m_afterSignature, m_plainKey, m_sharpKey
            std::weak_ptr<srup_app::EngineJob> job;     // gone with its version
            uint64_t part = 0;                          // the unfinished colours it shows (ColorPart::id): gone with them
            std::shared_ptr<srup_app::ImagePyramid> after;
            std::shared_ptr<srup_app::HostImage> plain; // may be the one of other sides too
        };
        std::vector<AfterSide> m_sides; // the oldest first; the one on screen is not among them
        void KeepSide();
        static bool PartThere(ItemWork const& w, uint64_t part);
        bool TakeSide(std::wstring const& signature, std::wstring const& place, std::wstring const& base, ItemWork const& w);
        bool ComposedTogether(uint64_t id);
        uint64_t HostMemoryToCome() const;
        static uint64_t MemoryToCome(Version const& v); // what one upscale can still take, to its saved result
        // The settings an upscale of a still and its operations are made with: all that JobKey has, and the operations.
        struct SettingsStep
        {
            srup_app::UpscaleOptions options;
            double overlap = 0.10;
            srup_app::Tiling tiling = srup_app::Tiling::Fitted;
            std::wstring model;
            srup_app::VaePrecision vaePrecision = srup_app::VaePrecision::Fp16;
            bool fastVae = false, flashAttention = true, int8Attention = false, int8Fused = true;
            bool operator==(SettingsStep const&) const = default;
        };
        SettingsStep CurrentStep() const;
        bool StepsHere(); // the picture shown has undo
        void ResetHistory(uint64_t id);
        void NoteStep();
        void CommitStep();
        void StepSettings(int32_t by);
        void ApplyStep(SettingsStep const step);
        std::vector<SettingsStep> m_steps; // of the picture `m_stepsItem`; the settings are those of m_steps[m_step]
        size_t m_step = 0;
        uint64_t m_stepsItem = 0;
        Microsoft::UI::Dispatching::DispatcherQueueTimer m_stepTimer{nullptr}, m_versionTimer{nullptr};
        std::vector<uint64_t> m_runIds;
        srup_app::RunPipeline m_pipeline;   // the order of decoding, GPU and writing (files in parallel)
        std::set<uint64_t> m_runWrites;     // files of this run whose PNG is being written
        bool m_runSizesPending = false;     // the sizes of the run's files are being read: the bar shows activity
        std::unordered_map<uint64_t, std::chrono::steady_clock::time_point> m_writeStarted; // a run's result writes, timed
        double m_writeSeconds = 0;          // the time of the writes measured in this session, and their number
        int32_t m_writesMeasured = 0;
        uint64_t m_runItem = 0, m_runRequest = 0, m_runGeneration = 0;
        size_t m_runSkipped = 0;
        int32_t m_writesFailed = 0; // results of the run, one after the other, that the disk did not take
        // What the last run says when files of it have no result, and the picture and settings it is shown for: until another
        // picture or other settings, the next add or run.
        std::wstring m_runNote, m_runNoteKey;
        std::wstring m_heldNote; // the m_runNote that says how many paid results are kept (RemoteEndHeld),
        size_t m_heldNoted = 0;  // and that number: another one, and it is taken away (RemoteHeldChanged)
        std::wstring m_scanNote; // the last scan's note for the status line (tree copies left out), until the next add or run
        std::set<std::wstring> m_reportsFailed; // report files that could not be written in this run (said once)
        std::map<std::wstring, std::set<std::string>> m_reportSkipped; // per report: sources listed as skipped already
        std::chrono::steady_clock::time_point m_runStart{}, m_lastTileAt{};
        int32_t m_tilesSinceMark = 0; // tiles seen since m_lastTileAt (the time per tile is measured over one tile per card)
        std::set<std::wstring> m_reserved; // output names given in this run
        std::unique_ptr<srup_app::FolderFiles> m_treeSources; // copy of the folder tree: the source folders, read once per run
        std::map<uint64_t, std::function<void()>> m_writesPending; // by m_writeCounter: called when the window closes before TakeWritten; may be empty
        std::shared_ptr<std::atomic<int>> const m_writers = std::make_shared<std::atomic<int>>(0); // threads writing a result: waited for when the window closes
        uint64_t m_writeCounter = 0;
        winrt::com_ptr<ITaskbarList3> m_taskbar;
        std::unordered_map<uint64_t, DroppedResult> m_dropped; // rows made from a dropped result, with its record
        uint64_t m_restoreAfterScan = 0; // a dropped result whose settings wait for the model list (0 = none)
        std::optional<SettingsStep> m_restoreUndo;
        std::shared_ptr<srup_app::ImagePyramid> m_after; // the viewer's "after" side of the current file
        std::shared_ptr<std::atomic<uint64_t>> m_afterGeneration = std::make_shared<std::atomic<uint64_t>>(0);
        std::shared_ptr<srup_app::ColorStats> m_afterStats = std::make_shared<srup_app::ColorStats>();
        int32_t m_afterStatsTiles = 0; // the tiles present when m_afterStats was last started (UI thread)
        std::wstring m_afterSignature;
        std::wstring m_afterPlace; // the picture and its size on screen
        std::wstring m_afterBase; // its part before the operations: same file, same job, same displayed size
        // The "after" side before Restore colors and Sharpen, at the displayed size, kept while Restore colors is on:
        // a change of the colour settings (or of Sharpen) recolours it at once, before the exact patches come.
        std::shared_ptr<srup_app::HostImage> m_afterPlain;
        int64_t m_patchesDue = 0; // patches still to come: at 0 it is complete, and the "after" side as well
        bool m_recolorAll = false; // then its colours are brought up to date once (OnColorsChanged)
        bool m_afterWhole = false; // apart from those, the "after" side has all it is to show (SyncAfter): it can be kept
        std::weak_ptr<srup_app::EngineJob> m_afterJob; // then: whose it is
        uint64_t m_afterPart = 0; // the unfinished colours it shows, as AfterSide::part
        // What the "after" side shows where no tile is computed yet: the source with the colours to come
        // (SyncAfterSource), and the picture and part of it that belongs to.
        std::wstring m_afterSourceKey, m_afterSourcePlace;
        std::wstring m_plainKey; // what m_afterPlain holds: m_afterBase with Fidelity and Color fix; empty = nothing usable
        std::wstring m_sharpKey; // the Sharpen the "after" side shows
        Microsoft::UI::Dispatching::DispatcherQueueTimer m_afterTimer{nullptr};
        bool m_tonesMoved = false; // its next tick is for other tiles too
        Microsoft::UI::Dispatching::DispatcherQueueTimer m_previewTimer{nullptr};
        uint64_t m_previewRequest = 0, m_previewItem = 0;
        std::shared_ptr<srup_app::TileOrder> m_previewOrder;
        int32_t m_previewLeftOut = 0; // tiles in view that the memory has no room for
        std::wstring m_previewHeld;   // the PreviewView() whose preview, or run, was cancelled: none starts by itself until it is another
        bool m_previewFocusSet = false;
        double m_previewFocusX = 0, m_previewFocusY = 0; // output pixels: the last click on the image
        winrt::hstring m_engineProblemTitle, m_engineProblem; // why there is no engine; empty while loading or when it works
        bool m_loading = true; // true until the stored values are in the controls: XAML loading fires change events (a slider coerced to its minimum)
        bool m_settingsOpen = false;
        double m_paneMin = 0.0;       // effective pixels: the width at which the pane's drop-downs show their longest entry
        bool m_splitDragging = false;
        double m_splitStartX = 0.0;
        double m_splitStartWidth = 0.0;

        srup_app::Queue m_queue;
        srup_app::ExtensionSet m_extensions;      // what Windows can decode, read once at start
        Windows::Foundation::Collections::IObservableVector<Windows::Foundation::IInspectable> m_rows{nullptr};
        std::unordered_map<uint64_t, SRUpscale::QueueRow> m_rowById;
        std::unordered_map<uint64_t, srup_app::PixelSize> m_sizeById; // displayed sizes read so far ({0,0}: unreadable)
        uint64_t m_current = 0;                   // the item shown in the viewer
        bool m_running = false;                   // a run is in progress (milestone 5); drops then append

        // A run on a rented GPU (MainWindow.Remote.cpp).
        std::shared_ptr<srup_app::RemoteRun> m_remote; // shared only with the thread that waits for its Shutdown
        bool m_remoteRunning = false;   // from Start's Ok until Ended has come and the last result is saved
        bool m_remoteAsking = false;    // from the click until the dialog is closed, and while results are saved first
        bool m_remoteEnded = false;     // Ended came:
        srup_app::RunProblem m_remoteEndProblem;
        bool m_remoteEndConfirmed = false;
        std::map<uint64_t, RemoteItem> m_remoteItems;
        size_t m_remoteAll = 0, m_remoteGood = 0, m_remoteSkipped = 0; // pictures: taken and not cancelled, done, too small
        std::set<uint64_t> m_remoteGivenBack; // pictures of the run that it did not do: they were set to Waiting again
        bool m_remoteFirstTold = false; // that its first machine did not work
        int64_t m_remoteTiles = 0, m_remoteTilesDone = 0; // of m_remoteAll; done: of those that are over
        std::deque<RemoteDone> m_remoteDone;
        std::optional<RemoteDone> m_remoteNow; // one import and save at a time
        std::shared_ptr<ImportBox> m_remoteImport; // its import, until that is taken
        bool m_remoteHeldTold = false;  // that a result of this run is kept because there was no memory to import it
        srup_app::SaveFirst m_saveFirst; // the results of a "Save first", and what starts after it
        RunAnswer m_saveFirstRun;
        uint64_t m_remoteWriting = 0;   // the picture whose WriteResult is `m_remoteNow`'s; 0 while it is imported
        int m_remoteBad = 0;            // results in a row that could not be received, imported or written
        bool m_remoteNotWritten = false; // the run was stopped because of them
        bool m_remoteStopping = false;  // Stop was asked for: the next click is "Destroy now"
        std::chrono::steady_clock::time_point m_remoteStopAt{}; // when: the rest of a double click is no click
        srup_app::GpuSteps m_remoteWithout; // what the user agreed to leave out of this run
        bool m_remoteSkinTold = false;  // that this run is without Skin tones
        std::wstring m_remoteModel;     // RemoteSetup::model of this run
        std::deque<RemoteBatch> m_remoteBatches; // the first is being planned while m_remotePlanning, and stays here until it is
        bool m_remotePlanning = false;
        std::shared_ptr<std::atomic<bool>> m_remotePlanStop;
        std::shared_ptr<RemoteDialog> m_remoteDialog;
        srup_app::VastLeftovers m_remoteLeft; // the last answer to a search for machines left, and its problem
        srup_app::RunProblem m_remoteLeftProblem;
        std::wstring m_startNote;       // ShowStartNote's text
        bool m_startNoteCrash = false;
        bool m_remoteNoted = false;     // a rental was noted on the disk then
        bool m_remoteRealNoted = false; // this window does not rent for real, and a real rental is noted on the disk
        std::chrono::steady_clock::time_point m_remoteRealLookedAt{};
        uint64_t m_remoteLook = 0;      // the number of the last search
        std::chrono::steady_clock::time_point m_remoteLookedAt{};
        std::wstring m_rentBarKey;      // what the bar shows, to leave it alone when nothing changed
        bool m_remoteStatusShown = false; // the status line and the progress bar are the remote run's
        bool m_remoteAwake = false;     // it keeps the PC awake
        std::wstring m_remoteTip;       // the status line's tooltip while it has details (empty: its own text)
        Microsoft::UI::Dispatching::DispatcherQueueTimer m_remoteTimer{nullptr};
        srup_app::RemoteClose m_remoteClose;
        std::chrono::steady_clock::time_point m_closeSince{}; // since when the window waits to close
        bool m_closeAsking = false, m_closeDecided = false;
        winrt::hstring m_closeTitle; // of the question that is open
        bool m_closeBox = false;        // the question is a message box: it cannot be hidden
        uint64_t m_closeQuestion = 0;   // the number of the question asked: an answer to an earlier one counts no more
        Microsoft::UI::Xaml::Controls::ContentDialog m_closeDialog{nullptr};

        bool m_selectingRow = false;
        // The latest request to show the queue menu, kept to reopen or retry it (OnQueueMenuClosed)
        Microsoft::UI::Xaml::Controls::ListViewItem m_menuRow{nullptr};
        Windows::Foundation::Point m_menuPoint{};
        bool m_menuHasPoint = false;
        bool m_reopenMenu = false;                // a right-click landed while the menu was open
        bool m_menuAwaitingOpen = false;          // shown, but not yet opened
        uint64_t m_menuRequestedAt = 0;
        bool m_menuRetried = false;
        uint64_t m_menuShownAt = 0;               // tick count when a right-button release showed the queue menu
        bool m_mouseHookInstalled = false;
        Microsoft::UI::Xaml::Controls::ScrollViewer m_wheelViewer{nullptr};
        double m_wheelTarget = 0.0;
        uint64_t m_wheelAt = 0;
        uint64_t m_menuItemId = 0;                // the row the queue menu acts on (0: none, for a click below the rows)
        std::unique_ptr<srup_app::ViewRenderer> m_renderer;
        std::unordered_map<uint64_t, PlayerSources> m_videoSources; // the frame sources of each video item
        std::unique_ptr<srup_app::VideoPlayer> m_player;
        uint64_t m_playerItem = 0;                  // the video item in the player (0: none)
        uint64_t m_playerSerial = 0;                // the player's pair last shown
        int64_t m_stillPts = srup_app::kNoPts;      // the frame shown as a still, its "after" through the picture path
        bool m_settingTimeline = false;
        bool m_playerTicking = false;
        winrt::event_token m_playerTickToken{};
        Microsoft::UI::Dispatching::DispatcherQueueTimer m_playerTimer{nullptr};
        bool m_playPending = false;                 // play once the seek in progress has landed
        double m_processedShown = -1;               // the processed end the timeline shows
        std::wstring ProblemMessage(srup_app::VideoJobProblem problem, std::string const& error, srup_app::VideoItem const* v = nullptr) const;
        void SetVideoModel(srup_app::VideoItem& v, std::string const& frameFunction);
        std::wstring VideoModelName(srup_app::VideoItem const& v) const;
        std::string ChosenModelKey() const;
        double EstimateVideo(srup_app::QueueItem const& item, srup_app::VideoFacts const& facts, int32_t w, int32_t h) const;
        void ReestimateVideos();
        // The options pane's groups (PaneGroups.h): the rule on a change of the queue's kinds, and the headers' summaries.
        void ApplyPaneGroupRule();
        void UpdatePaneSummaries();
        int m_queueKinds = 0; // srup_app::QueueKinds of the queue when the rule last looked
        // The Creativity a new video job takes: the one slider's value, full range, no pin (video plan 12.8, owner's decision).
        int32_t VideoCreativity() const;
        // The rewrites of finished MP4s running (RewriteVideo): closing the window cancels them.
        struct RewriteState
        {
            std::atomic<bool> cancel{false};
            std::atomic<int> running{0};
        };
        std::shared_ptr<RewriteState> m_rewrites = std::make_shared<RewriteState>();
        // What PrepareJob needs to make a video's still as its job makes the frame (VideoBackend::PrepareStill).
        struct StillRequest
        {
            std::shared_ptr<srup_app::VideoBackend> backend;
            srup_app::VideoFacts facts;
            srup_app::VideoMode mode;
            int32_t creativity;
            std::wstring transformer;
            std::shared_ptr<srup_app::ImagePyramid const> image;
        };
        int m_videoTicks = 0;
        void OnVideoJobReady(uint64_t id, std::unique_ptr<srup_app::VideoJob> job, std::string error, srup_app::VideoJobProblem problem, bool resumed);
        void StartVideoTimer(uint64_t id);
        void ReopenPlayer(uint64_t id);
        uint64_t m_videoCreating = 0; // the video item whose job is being created or continued on the thread pool
        std::shared_ptr<srup_app::VideoBackend> m_videoBackend;          // the video module's, or the test one (FakeVideo.h)
        std::shared_ptr<std::atomic<srup_app::Engine*>> m_videoEngine = std::make_shared<std::atomic<srup_app::Engine*>>(nullptr); // the jobs' way to m_engine
        std::unordered_map<uint64_t, srup_app::VideoFacts> m_videoFacts; // what was read of each video item
        std::set<uint64_t> m_videoProbing;          // video items being read
        std::unique_ptr<srup_app::VideoJob> m_videoJob; // the job running or paused in memory (one at a time)
        uint64_t m_videoItem = 0;                   // its item
        bool m_videoRunning = false;                // a video run: the videos one after another
        bool m_videoStopping = false;               // Stop asked, the job writing what it has in hand
        std::set<uint64_t> m_videoTried;            // the videos this run has started (a failed one is not retried)
        Microsoft::UI::Dispatching::DispatcherQueueTimer m_videoTimer{nullptr};
        bool m_settingVideoMode = false;
        srup_app::ViewState m_view;
        std::shared_ptr<srup_app::ImagePyramid const> m_image; // the decoded current file
        uint64_t m_imageId = 0;
        std::shared_ptr<std::atomic<uint64_t>> m_decodeGeneration = std::make_shared<std::atomic<uint64_t>>(0);
        double m_shownReduction = 1;              // below 1 when the output is over what a graphics card shows in one piece
        winrt::com_ptr<BeforeAfterDivider> m_divider;
        bool m_holdBefore = false;                // B held: the "before" side everywhere
        bool m_afterOnly = false;                 // the "after" side everywhere, after a right-click (ToggleAfterOnly)
        bool m_twoSides = false;                  // there are two sides to compare (ShowSides)
        uint64_t m_afterOnlyAt = 0;
        bool m_renderPending = false;
        winrt::event_token m_renderingToken{};
        bool m_viewPressed = false, m_viewMoved = false, m_viewDragging = false;
        Windows::Foundation::Point m_pressAt{};
        double m_pressOx = 0, m_pressOy = 0;
        std::map<uint32_t, Windows::Foundation::Point> m_touches;
        bool m_pinching = false;
        double m_pinchDistance = 1, m_pinchZoom = 1;
        Windows::Foundation::Point m_pinchMid{};
        ViewCursor m_cursorKind = ViewCursor::None;
        HCURSOR m_cursorZoom = nullptr, m_cursorOpen = nullptr, m_cursorClosed = nullptr;
    public:
        HCURSOR m_viewCursor = nullptr;           // the viewer's own cursor while the pointer is over it (nullptr: WinUI's)
    private:
        std::shared_ptr<std::atomic<uint64_t>> m_addGeneration = std::make_shared<std::atomic<uint64_t>>(0);
        bool m_scanning = false; // an add is being scanned
        std::deque<std::vector<std::wstring>> m_addsWaiting; // joining adds that came meanwhile, scanned after it one by one
        winrt::event_token m_closingToken{};
    };
}

namespace winrt::SRUpscale::factory_implementation
{
    struct MainWindow : MainWindowT<MainWindow, implementation::MainWindow>
    {
    };
}
