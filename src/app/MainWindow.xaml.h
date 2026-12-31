#pragma once
#include "MainWindow.g.h"

#include "Adapters.h"
#include "ColorRestore.h"
#include "Colorize.h"
#include "Compose.h"
#include "Buckets.h"
#include "TrueSize.h"
#include "TwoPasses.h"
#include "Divider.h"
#include "DragPace.h"
#include "FineTimer.h"
#include "Downloader.h"
#include "EditSteps.h"
#include "FillClicks.h"
#include "Grey.h"
#include "Engine.h"
#include "Gpus.h"
#include "ImageDecode.h"
#include "ModelCatalog.h"
#include "ModelPage.h"
#include "ModelsHost.h"
#include "ObjectFinder.h"
#include "OldColor.h"
#include "RemotePlan.h"
#include "RemoteRun.h"
#include "SplitRun.h"
#include "PaneLayout.h"
#include "PhotoEdits.h"
#include "Progress.h"
#include "Restore.h"
#include "RunPipeline.h"
#include "Queue.h"
#include "Settings.h"
#include "Sizes.h"
#include "RedrawLayer.h"
#include "RedrawRun.h"
#include "RedrawTurns.h"
#include "SmallFaces.h"
#include "SkinTones.h"
#include "SoftCard.h"
#include "SoftRun.h"
#include "StrokeWishes.h"
#include "StrokesOnGrey.h"
#include "TestSources.h"
#include "TileStore.h"
#include "TouchLive.h"
#include "TouchPaneHost.h"
#include "TouchRules.h"
#include "TouchShow.h"
#include "RedrawVeil.h"
#include "TouchView.h"
#include "TreatAs.h"
#include "TreeCopy.h"
#include "VideoJob.h"
#include "VideoPlayer.h"
#include "ViewMath.h"
#include "AfterPicture.h"
#include "RecolorRun.h"
#include "ViewRenderer.h"

#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <optional>
#include <set>
#include <ShObjIdl_core.h>
#include <future>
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
        bool applied = false;  // its settings were taken over, and with them its small faces, but not for ...
        std::set<std::wstring> own; // ... what the photo was upscaled with before (FacesMadeWith): Undo brings that back with its own
    };
    DroppedResult ReadDroppedResult(std::wstring const& path); // any thread
    bool HasResultRecord(std::wstring const& path);           // any thread

    // From a worker thread: `f` on the window's, for what the window waits for. As long as there is no memory for that it tries again.
    void TellWindow(Microsoft::UI::Dispatching::DispatcherQueue const& window, Microsoft::UI::Dispatching::DispatcherQueueHandler const& f) noexcept;
}

namespace srup_app
{
    class FaceNet;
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
        void OnUltraClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnEjectClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnThemeClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnAdvancedClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnTouchUpClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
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

        // The dividers beside the viewer: of the options pane and of the Touch-up panel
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
        void OnRedEyeToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnSmallFacesToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnToneToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnToneDownloadClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnColorModelListOpened(Windows::Foundation::IInspectable const&, Windows::Foundation::IInspectable const&) { m_colorListOpen = true; }
        void OnColorModelListClosed(Windows::Foundation::IInspectable const&, Windows::Foundation::IInspectable const&);
        void OnColorDownloadRow(int32_t row);
        void OnTrueSizeKeepChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        void OnResizeNumberChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        void OnResizeExpanding(Microsoft::UI::Xaml::Controls::Expander const&, Microsoft::UI::Xaml::Controls::ExpanderExpandingEventArgs const&);
        void OnResizeCollapsed(Microsoft::UI::Xaml::Controls::Expander const&, Microsoft::UI::Xaml::Controls::ExpanderCollapsedEventArgs const&);
        void OnParallelChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        void OnPassesResizeToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void UpdatePassesUi();
        void OnPassesChanged();
        void OnUpscaleOnChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnFileFormatChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnTrueSizeToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnScaleAutoClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnOutputNumberPicked(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnOutputNumberTyped(Microsoft::UI::Xaml::Controls::ComboBox const&, Microsoft::UI::Xaml::Controls::ComboBoxTextSubmittedEventArgs const&);
        void OnOutputNumberFocus(winrt::Windows::Foundation::IInspectable const&, winrt::Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnSaveAutoToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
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
        bool LookChanged() override; // ModelsHost
        void ColorTitleBar();
        bool m_titleBarColored = false;
        void LoadOptionsToUi();
        void SyncValueControls();
        void ComputePaneMinimum();
        // A pane at the side of the window, for the functions that both have in common.
        struct SidePane
        {
            Microsoft::UI::Xaml::Controls::ColumnDefinition column{nullptr};
            Microsoft::UI::Xaml::Controls::Primitives::Thumb splitter{nullptr};
            Microsoft::UI::Xaml::Shapes::Rectangle line{nullptr};
            srup_app::PaneSide side = srup_app::PaneSide::Left;
            double least = 0;        // 0: not measured yet
            double* kept = nullptr;  // its setting
        };
        SidePane PaneOf(Windows::Foundation::IInspectable const& splitter);
        void ApplyPaneWidth(SidePane const& pane);
        double PaneMaximum(SidePane const& pane);
        void SetPaneWidth(SidePane const& pane, double requested);
        // The Touch-up panel's place in the window (MainWindow.TouchPanel.cpp).
        void SetupTouchPanel();
        void ShowTouchPanel(bool open); // does not touch the setting
        bool TouchPanelOpen() const { return m_touchPanelOpen; }
        void KeepWindowWide();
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
        // The job of a file being made anew, of its input with the edits (HealJob), and who waits for it.
        struct Healing
        {
            std::shared_ptr<srup_app::EngineJob> job; // the one it replaces
            std::vector<std::function<void(srup_app::EngineError const&)>> waiters;
            std::atomic<bool> dropped{false}; // nobody wants it any more: the worker thread need not finish
            std::shared_ptr<void const> layers; // its wish for the exact strokes (LayersFor), until then
            std::shared_ptr<srup_app::RedrawLayer const> redrawn; // 16x: what the second pass is made with (Version::secondOf)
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
            int32_t earlierTiles = 0;                                // several passes: the tiles of those before the last one, whose job this is
            srup_app::SecondPass pass;                               // what the second is: that of 16x, or of True size
            srup_app::TrueSizePlan sized;                            // True size: what the photo was reduced to, if it was
            bool secondFailed = false;                               // the second job could not be made: not again by itself
            std::shared_ptr<srup_app::EngineJob> before;             // after a stroke, until the second job is made: the one before, for its tiles
            // Ultra upscale (Ultra.h; MainWindow.Ultra.cpp): `job` is its last pass, made of `first`; or of `middle`, True size's own second pass (`pass`), which
            // is planned, and has its `middleBefore`, as `job` is and has.
            std::shared_ptr<srup_app::EngineJob> middle, middleBefore;
            // Recover tones comes before the upscale. The job is made for the adapter `toneId` ("": none); until that has made
            // its pass, `toned` is empty, and the job says only which tiles there will be: none is computed (JobWaits). Then
            // HealJob makes the job anew, of the photo as `input` shows it (PhotoEdits.h) with `toned` laid on as far as `options` say.
            std::string toneId;
            srup_app::Engine::Fields toned;
            // The job is of the black-and-white copy of the photo (healed, with Recover tones), for a guided colorizer: its result
            // is never to be had without that one's colours. `options` say for which adapter it was made; any of its kind will do.
            bool greyed = false;
            // The job is of the photo painted (MainWindow.Paint.cpp) by the adapter `paintId` ("": not); as with the tones, `painted` is
            // empty until that has made its pass.
            std::string paintId;
            srup_app::Engine::Fields painted;
            // The photo's touch-up (MainWindow.TouchUp.cpp): the one the job is to have, and the one its picture has. Until both are the same the
            // job waits as it does for the tones. nullptr: none.
            srup_app::TouchStatePtr touch, touched;
            int32_t strength = -1, strengthIn = -1; // the same of the Recolor strength, where it is in the tiles (StrengthInside); -1: it is not
            // The signal that colors what its strokes and fills ask for (StrokePass), the one the job is to have and the one its picture has; "": none, they
            // are laid on as they are.
            std::string strokesId, strokesIn;
            srup_app::Engine::Fields strokesOf; // that signal's answer in the picture
            std::wstring thingsIn; // `things` of the picture
            std::wstring things; // the file of the network that says what thing a stroke is on (Engine::FieldsRequest), "": none
            std::shared_ptr<srup_app::TouchedPicture const> touchPicture; // what `touched` made of the picture
            std::shared_ptr<srup_app::PhotoLight> light;                  // of `input`, for the touch-up
            std::wstring key;                          // JobKey() the job was made for
            std::wstring base;                         // and JobKeyBase(): the same without the touch-up
            uint64_t family = 0;                       // of a job and those that have taken its place for another touch-up: a number of theirs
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
            std::optional<srup_app::BwMeasure> measured; // of `input`, for the signals (Grey.h); not there until one asks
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
            bool boughtSimple = false; // and Advanced was off when they were bought (Switched)
            // The colour choice (ColorSetting) that was left out of such a result, else empty. As long as it is the choice of the
            // settings, OptionsFor says Never for this picture: the viewer shows what the file has.
            std::string colorLeftOut;
            int32_t redEyes = -1;       // Prepared::redEyes
            srup_app::GpuSteps leftOut; // the steps that were left out of it: `options` are without them
            srup_app::FileChoice fileOfRun; // of a `rented` one: what its run was to save it as
            bool healFailed = false;            // the job could not be made of its input with the edits (HealJob): the same
            // Skin tones: what is known of the skin in the job's picture, and the step on screen (MainWindow.Skin.cpp).
            std::shared_ptr<srup_app::SkinOfPicture> skin;
            srup_app::SkinStep skinStep;
            uint64_t skinFamily = 0; // of the job that `skin` is of
            // What is redrawn of it (MainWindow.Redraw.cpp): it lies on the tiles as the operations do, of 16x on those of the first pass; `secondOf`: what
            // `job` was made with there.
            std::shared_ptr<srup_app::RedrawLayer const> redrawn, secondOf;
            // What is known of its soft parts (SoftRun.h): with the switch off too, so that they are there again at once. nullptr: nothing was asked for yet.
            std::shared_ptr<srup_app::SoftKept> soft;
            std::shared_ptr<srup_app::SoftLayer const> softLook; // after a touch-up, until that knows it for the new job: how it was (SoftLook), for the screen
        };
        // The small faces of a photo (MainWindow.SmallFaces.cpp)
        struct FaceSearchUnderWay // ends with whoever wanted it
        {
            std::shared_ptr<std::atomic<bool>> stop = std::make_shared<std::atomic<bool>>(false);
            ~FaceSearchUnderWay() { *stop = true; }
        };
        struct PhotoFaces
        {
            std::weak_ptr<srup_image const> of;                 // the photo, as it goes into the model
            std::optional<std::vector<srup_app::FaceBox>> found; // all of them, in the photo itself
            std::vector<srup_app::FaceBox> blurred;             // and those of the extra look, for the soft parts alone (FindBlurred)
            std::shared_ptr<srup_app::SmallFaces const> plan;   // what is rebuilt of them, for ...
            double scale = 0;                                   // ... this one, ...
            std::wstring settings;                              // ... and drawings made with these (FacesMadeWith): they were looked through
            std::unique_ptr<FaceSearchUnderWay> search;
            std::optional<std::vector<bool>> covered;           // the windows that lay in soft parts, and were not looked through; nothing: not looked yet, or from a record
            bool failed = false;                                // they could not be looked for
        };
        struct FaceFile // the network's file, read once
        {
            explicit FaceFile(std::wstring p) : path(std::move(p)) {}
            std::shared_ptr<srup_app::FaceNet const> Net();
            std::wstring const path;
            std::mutex lock;
            std::shared_ptr<srup_app::FaceNet const> net;
            bool failed = false;
        };
        struct HeldRaw;
        // The passes before the last one, under way for a file (EarlierRunner). They stop when this goes.
        struct EarlierRun
        {
            std::shared_ptr<std::atomic<bool>> stop = std::make_shared<std::atomic<bool>>(false); // the preparing thread's, too
            int32_t pass = 0, passes = 0; // the one the card works on, from 1; 0: none yet
            EarlierRun() = default;
            EarlierRun(EarlierRun const&) = delete;
            EarlierRun& operator=(EarlierRun const&) = delete;
            ~EarlierRun() { *stop = true; }
        };
        struct ItemWork : Version // the version of the settings as they are, or were when it was made (`key`)
        {
            std::shared_ptr<HeldRaw> held; // a paid result that this PC had no memory to import: Upscale tries it again
            std::optional<bool> begunSimple; // Advanced was off when its last run began it (Simple)
            std::vector<Version> kept;    // earlier ones of the picture shown, the oldest first (MainWindow.Versions.cpp)
            std::string plainKey;         // what the photo is like without strokes (Engine::PlainColors), for this signal, input and tones
            std::shared_ptr<srup_app::Engine::PlainColors> plain;
            std::string unpaintedKey;     // and of one that is colored from black and white, its whole coloring without them (Engine::Unpainted):
            srup_app::EngineImage unpaintedOf; // for this input
            std::shared_ptr<srup_app::Engine::Unpainted> unpainted;
            std::string graysKey;                 // the same for its gray strokes, whatever look it has
            srup_app::EngineImage graysOf;
            std::shared_ptr<srup_app::Engine::GrayPasses> grays;
            srup_app::EngineImage source; // the photo: `file`, or its pixels without red eyes
            srup_app::EngineImage file;   // as the engine read it (hash, metadata)
            std::shared_ptr<std::vector<uint8_t> const> alpha; // and, in Auto, its transparency, when it has any (PhotoSource)
            std::shared_ptr<Healing> healing;
            std::shared_ptr<Healing> second; // 16x: the second pass's job being made, of the first's result
            bool preparing = false;
            std::wstring preparingKey; // JobKeyBase(): the touch-up comes when the job is there, as it is then
            std::vector<std::function<void(bool)>> waiters;
            std::shared_ptr<EarlierRun> earlier;
            srup_app::EngineError earlierFailed; // why there is no job, when it was one of those passes
            std::wstring error;
            bool skipped = false; // in Auto (training buckets), too small: there is no job
            bool colorPredicting = false;
            bool colorizing = false;
            std::string overlayAsked;    // the adapter whose overlay was asked for (once: not again after a failure)
            bool overlayPending = false; // not there yet: until then the viewer keeps the colours it shows
            srup_app::EngineError passFailed; // in a run: why this file gets no result
            bool colorizeFailed = false; // the colorizer could not run for the last result written: it has no new colours
            std::vector<std::weak_ptr<srup_app::AdapterFields const>> lastPasses; // of signals and styles, the newest last (LimitPasses)
            bool skinMaking = false;     // a step is being made
            bool skinFailed = false;     // of the last result written: its skin could not be looked for
            PhotoFaces faces;
            struct RedrawMaking
            {
                std::wstring wish; // RedrawWishOf
            };
            std::shared_ptr<RedrawMaking> redrawMaking; // `redrawn` on its way
            std::optional<std::wstring> redrawFailed;   // the wish that could not be done, "" too: not again by itself
        };
        // What PrepareJob gives Colorize: the measure and, when a colorizer is selected, its chroma. And the adapter of Recover
        // tones the job is made for, and whether a guided colorizer is to colour it.
        struct ColorizePrepared
        {
            double residue = -1;
            std::optional<srup_app::BwMeasure> measured; // of the input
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
            std::shared_ptr<std::vector<uint8_t> const> alpha;
        };
        // True size (MainWindow.TrueSize.cpp; TrueSize.h).
        struct TrueSized
        {
            srup_app::TrueSizeMeasure measure;
            srup_app::TrueSizePlan plan;
        };
        static bool MeasureInto(srup_app::EngineImage const& photo, srup_app::TrueSizeMeasure& measure, srup_app::EngineError& error); // on a worker thread
        // The options with this photo's own Keep, or without True size where it is not used: 16x, a video, Flash, a signal that draws photos anew.
        srup_app::UpscaleOptions WithTrueSize(uint64_t id, srup_app::UpscaleOptions o, bool simple) const;
        winrt::hstring TrueSizeOff(uint64_t id, srup_app::UpscaleOptions const& o) const; // why it is not; empty: it is
        std::optional<srup_app::TrueSizeMeasure> MeasureOf(uint64_t id) const;
        srup_app::InputPlan PlanFor(uint64_t id, srup_app::PixelSize source, srup_app::UpscaleOptions const& o) const; // PlanInput with what is known of the photo
        int32_t SecondScale(uint64_t id) const; // of the file's second pass, 0 for none
        std::string TrueSizeRecord(uint64_t id, Version const& v, srup_app::OutputSettings const& out) const;
        static std::wstring ChainText(srup_app::TrueSizePlan const& p); // of ChainPart
        double KeepOf(uint64_t id) const;
        void SetKeep(uint64_t id, double percent);
        void ShowTrueSize(srup_app::QueueItem const* item, srup_app::PixelSize source, srup_app::InputPlan const& plan); // the switch, what it says, and the box
        bool WantsMeasure(uint64_t id) const; // on, or it may help
        std::wstring ChainPart(uint64_t id, srup_app::UpscaleOptions const& o) const; // of JobKeyBase: the passes of True size
        void ChainResult(uint64_t id);
        std::wstring Chained(std::wstring key, uint64_t id, srup_app::UpscaleOptions const& o) const; // ... put in once they are known
        void MeasureLater(uint64_t id, bool soon = false); // where no job is to come that would
        void MeasureRun(bool anew);                        // the files of the run that wait
        void TakeMeasure(uint64_t id, std::wstring const& path, srup_app::TrueSizeMeasure const& measure);
        void RenewTrueSize(); // its texts, the Keep box and the viewer's shape, after a change of anything it depends on
        void TakeTypedKeep();

        // Output size and Auto of Scale (MainWindow.OutputSize.cpp; OutputSize.h).
        srup_app::UpscaleOptions Asked(bool simple) const; // the settings, with what Advanced hides or without, and 16x off with Auto
        srup_app::UpscaleOptions Resolved(uint64_t id, srup_app::UpscaleOptions o, bool simple) const; // Asked, as it is for this photo
        int32_t ScaleFor(srup_app::PixelSize source, srup_app::UpscaleOptions const& o) const; // what Auto picks
        static int32_t ScaleFor(srup_app::PixelSize source, srup_app::UpscaleOptions const& o, int32_t scales);
        int32_t ScalesHere() const; // which of 1x, 2x, 4x the model has, as bits 1, 2 and 4
        void ReadSizeFirst(uint64_t id, std::function<void(bool)> then); // and then PrepareJob
        static srup_app::PixelSize SavedSize(ItemWork const& w, srup_app::OutputSettings const& out); // what the model's output is reduced to at the end; 0: it is not
        static srup_app::PixelSize SavedSize(srup_app::InputPlan const& plan, srup_app::PixelSize source, srup_app::UpscaleOptions const& o); // the same before there is any
        void UpdateOutputUi();
        void ShowOutput(srup_app::QueueItem const* item, srup_app::PixelSize source, srup_app::InputPlan const& plan); // whether the size is reached, and what Auto picks
        void SetOutputNumber(double n);
        void TakeTypedOutput();
        void ForgetSize(uint64_t id);
        void ForgetSizes();
        double ShownOfResult() const { return m_shownReduction / m_resultReduction; } // the reduction as the user sees it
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
            int32_t earlierTiles = 0;   // Version::earlierTiles
            bool earlierFailed = false; // `error` is of the passes before the last one
            bool stopped = false;       // they were stopped: nobody waits for this any more
            srup_app::EngineImage file; // the one that was read; `source` is the same one, or a copy without red eyes
            int32_t redEyes = -1;       // how many were fixed; -1: not looked for, -2: could not be
            std::shared_ptr<TrueSized> sized; // True size: what was measured and planned
            srup_app::SecondPass pass;        // of `job`, when there is a `first`
            std::shared_ptr<srup_app::EngineJob> middle; // Version::middle
        };
        struct StillRequest;
        // All that PreparePicture needs: it reads no settings.
        struct PrepareRequest
        {
            bool withJob = true; // false: only what a job would be made of, the colours included
            std::wstring path;
            srup_app::EngineImage source; // as it was read; null: read from `path`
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
            std::shared_ptr<srup_app::TileChooser> chooser; // null: the tiles are those of `js`
            bool paintsAll = false; // the choice in "Treat as" says that the painter colours the photo, whatever is measured
            // Several passes: runs the job of one of them (from 1) on the engine and waits for it; the last number: the tiles made before it.
            std::function<srup_app::EngineError(std::shared_ptr<srup_app::EngineJob> const&, int32_t, int32_t)> runEarlier;
            std::shared_ptr<std::atomic<bool>> stop;
            std::optional<srup_app::OutputFormat> savedAs; // the type the result goes to by itself
            std::optional<srup_app::TrueSizeMeasure> known; // True size: the photo's, when it has been measured
        };
        std::wstring JobKey() const { return JobKey(m_current); }
        std::wstring JobKey(uint64_t id) const; // id: the file it is for (a video's still has its frame in it)
        std::wstring JobKey(uint64_t id, srup_app::UpscaleOptions const& o) const;
        std::wstring JobKeyBase(uint64_t id, srup_app::UpscaleOptions const& o) const; // without the touch-up
        std::wstring JobKeyBase(uint64_t id) const;
        // Touch-up (MainWindow.TouchUp.cpp).
        srup_app::TouchStatePtr TouchOf(uint64_t id) const;   // that applies: none with Advanced off, nor in a result of a rented GPU (TouchHeld)
        bool TouchWanted(uint64_t id) const { return !Simple(id) && TouchKept(id) != nullptr; } // whether its next upscale is to have one
        srup_app::TouchStatePtr TouchKept(uint64_t id) const; // whether it applies or not
        srup_app::TouchStatePtr TestTouch(uint64_t id) const;
        int32_t StrengthInside(srup_app::TouchStatePtr const& touch, srup_app::UpscaleOptions const& o) const;
        // Brush and Fill ask the model for their colors in a pass of their own, before the upscale. Who answers, or nullptr: nobody; for a file: its pass.
        srup_app::Adapters::Entry const* StrokeSignal() const;
        srup_app::Adapters::Entry const* StrokeSignal(srup_app::TouchStatePtr const& touch) const { return touch && touch->wishes ? StrokeSignal() : nullptr; }
        srup_app::Adapters::Entry const* StrokePass(uint64_t id);
        // Not for a photo that is colored from black and white: its strokes lie on the black-and-white photo when that is colored, and there is no other
        // coloring. By whose pass, or nullptr: the photo is another one, or has no strokes.
        srup_app::Adapters::Entry const* LinesBy(uint64_t id);
        bool LinesOn(uint64_t id);
        bool ColoredFromGrey(ItemWork& w, srup_adapter_info const& painter);
        bool StrokesAs(srup_app::RecordSettings const& r) const; // whether the strokes of this record would be colored by the same signal now
        srup_app::Adapters::Entry const* StrokesBy(srup_app::RecordSettings const& r) const; // by which
        std::string StrokeKey(uint64_t id, std::string const& signal); // of ItemWork::fields
        srup_app::Engine::Fields StrokeAnswer(uint64_t id, srup_app::TouchStatePtr const& touch); // when it is there
        std::wstring TouchPart(uint64_t id, srup_app::UpscaleOptions const& o) const { return TouchPart(TouchOf(id), o); } // of JobKey
        std::wstring TouchPart(srup_app::TouchStatePtr const& touch, srup_app::UpscaleOptions const& o) const;
        bool SetTouch(uint64_t id, srup_app::TouchStatePtr touch);
        void TouchChanged(uint64_t id);
        void TakeTouch(uint64_t id, ItemWork& w);
        void WatchTouchTest();
        bool TestPointer(UINT msg, WPARAM keys, POINT screen);
        static void TouchNote(std::string const& text);
        static void LimitPasses(ItemWork& w, srup_app::Engine::Fields const& made);
        // 16x: whether a file is made in two passes with the settings as they are, and the options that say so (off for a
        // video and in Auto).
        // The Advanced button (MainWindow.Advanced.cpp). Everything that computes, shows a result, makes a key or writes a record goes by the options in
        // effect; settings.options are the user's own, for the controls, the settings file and the steps of undo.
        bool Simple(uint64_t id) const; // a file under way is finished as it was begun
        srup_app::UpscaleOptions InEffect(uint64_t id) const;
        srup_app::UpscaleOptions InEffect() const;
        void ShowAdvanced();
        void ShowAsNow(uint64_t id); // a file that was begun the other way is done: it is shown as the button says
        void SetAdvanced(bool on);
        void TakeSimpleSettings(uint64_t id);
        void OfferTheRest();
        srup_app::UpscaleOptions StillOptions(uint64_t id) const;
        bool Twice(uint64_t id) const { return StillOptions(id).twice; }
        static bool FirstWaits(Version const& v) { return v.first && v.job && v.job->IsPlanned(); }
        // The job whose tiles come next, or are the last: with FirstWaits the one before the next that is only planned.
        static std::shared_ptr<srup_app::EngineJob> const& NextJob(Version const& v) { return !FirstWaits(v) ? v.job : v.middle && !v.middle->IsPlanned() ? v.middle : v.first; }
        static bool Whole(srup_app::EngineJob const& job) { return !job.IsPlanned() && job.TilesDone() == job.Grid().tile_count; }
        // The job whose result a colour adapter colours, and the one made of the picture itself: of 16x the first pass.
        static std::shared_ptr<srup_app::EngineJob> const& FirstJob(Version const& v) { return v.first ? v.first : v.job; }
        static int32_t TileCount(Version const& v) { return v.earlierTiles + v.job->Grid().tile_count + (v.first ? v.first->Grid().tile_count : 0) + (v.middle ? v.middle->Grid().tile_count : 0); }
        static int32_t TilesHeld(Version const& v) { return v.earlierTiles + v.job->TilesDone() + (v.first ? v.first->TilesDone() : 0) + (v.middle ? v.middle->TilesDone() : 0); }
        // The passes after `first`, planned; false: `v` stays as it is. `like`: with the tiling of this one.
        static bool PlanPasses(Version& v, std::shared_ptr<srup_app::EngineJob> const& first, srup_app::EngineError& error, srup_app::EngineJob const* like = nullptr);
        // Ultra upscale (MainWindow.Ultra.cpp).
        static bool IsUltra(Version const& v) { return v.job && v.job->IsFiner(); }
        static int32_t AskedScale(Version const& v) { return IsUltra(v) && !v.sized.Active() ? v.options.scale : FirstJob(v)->Grid().scale; } // what is redrawn goes by it
        static std::wstring FirstBase(Version const& v); // its `base`, as an upscale without Ultra has it that has the same first pass
        bool UltraOn(uint64_t id, srup_app::UpscaleOptions const& o) const; // whether the upscale of this file is one now: under way, or finished and shown
        winrt::hstring UltraOff() const;   // why there can be none of the photo shown; empty: there can
        winrt::hstring UltraBarred(uint64_t id, bool byModel = false) const; // the part of it that the settings decide, or of these only the model
        bool UltraBroken(bool byModel = false); // the one under way cannot go on with the settings chosen meanwhile: it was stopped
        void UpdateUltraUi();
        winrt::fire_and_forget AskForUltra();
        void StartUltra();
        void EndUltra();                   // its run is over: the photo's row is as it was
        void UltraWritten(uint64_t id, std::wstring const& path, std::wstring const& key, srup_app::EngineError const& e);
        double UltraSeconds(srup_grid const& g, int32_t tiles) const; // so many tiles of a pass, from what was measured; 0: nothing was
        double SecondsToCome(Version const& v) const;
        double UltraEstimate();            // of all that is still to be made for the photo shown, with the file
        std::string UltraRecord(Version const& v) const;
        uint64_t m_ultraRun = 0;           // the photo, while one is under way
        bool m_ultraAsked = false;         // the question is on screen
        bool m_ultraMade = false;          // this one's picture is there
        struct RowState                    // of the photo, before it
        {
            srup_app::ItemState state{};
            std::wstring error;
            bool doneEarlier = false;
        } m_ultraRow;
        std::unordered_map<uint64_t, std::set<std::wstring>> m_ultraDone; // the finished ones to be shown, by Version::key
        std::set<uint64_t> m_ultraWrites;  // of m_writesPending
        std::unordered_map<uint64_t, std::wstring> m_ultraUnsaved; // finished, and no file has it (UnsavedHere): Version::key
        winrt::hstring m_ultraTip;
        void MakeSecond(uint64_t id, std::function<void(srup_app::EngineError const&)> then = {});
        void OnSecondMade(uint64_t id, std::shared_ptr<Healing> const& making, std::shared_ptr<srup_app::EngineJob> const& job,
                          std::shared_ptr<srup_app::ImagePyramid const> const& view, srup_app::TileStore::Taken const& taken, srup_app::EngineError const& e);
        void PreviewFirst(uint64_t id);
        void RunPreview(uint64_t id, std::shared_ptr<srup_app::EngineJob> job, std::vector<int32_t> wanted);
        bool RoomForSecond(uint64_t id);
        bool FitsFileType(uint64_t id);
        void RefuseItem(uint64_t id, winrt::hstring const& why);
        std::vector<int32_t> TilesNearView(uint64_t id, srup_app::EngineJob const& job, double of) const; // `of`: output pixels to one of the job's
        srup_attention JobAttention() const;
        srup_job_settings JobSettingsNow(srup_app::UpscaleOptions const& options) const;
        static std::shared_ptr<FaceFile> const& Faces(); // Small face fix and Red eye removal; any thread
        static Prepared PreparePicture(PrepareRequest request); // any thread; blocking
        void PrepareJob(uint64_t id, std::function<void(bool)> then);
        void OnJobPrepared(uint64_t id, std::wstring const& key, srup_app::UpscaleOptions const& options, Prepared const& made);
        void TakePrepared(ItemWork& w, uint64_t id, std::wstring const& key, srup_app::UpscaleOptions const& options, Prepared const& p, bool rented = false);

        // Upscaling pictures on a rented GPU (MainWindow.Remote.cpp). The controller is RemoteRun; here is what the window
        // knows of the run, on the UI thread only.
        bool PictureRun() const { return m_running || m_remoteRunning; }
        bool OtherRun() const { return m_videoRunning || m_remoteRunning; }
        bool SixteenHere();
        struct RemoteSetup;
        bool TilesHere(RemoteSetup const& setup);
        struct RemoteSetup : std::enable_shared_from_this<RemoteSetup> // the settings of a click or of an add, all read at once
        {
            srup_app::UpscaleOptions options; // as the user has them, but for `skinLeftOut`
            srup_app::GpuSteps steps;         // of them: what they need this PC's card for
            bool simple = false;              // Advanced was off: they are what was left of them
            bool split = false;               // this PC takes a share (MainWindow.Split.cpp)
            bool skinLeftOut = false;         // Skin tones was on, and is off in `options`: the results come here, and no card is here for it
            srup_job_settings js{};
            srup_app::PictureChoices choices{};
            srup_app::FileChoice file;        // what the results are saved as, whatever is set by then: they are fetched for it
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
                std::wstring path;
                std::map<int32_t, std::wstring> keys; // JobKeyBase(id), by the scale: with Auto beside Output size each it could be, else one, at 0. There is no touch-up (`touched`)
                bool touched = false;   // it has a touch-up, which a machine cannot make: it is not sent, and waits
                std::wstring const& Key(int32_t scale) const { return keys.size() == 1 ? keys.begin()->second : keys.at(scale); }
            };
            std::map<uint64_t, Picture> pictures;
            int32_t scales = 0; // ScalesHere() of the click
            // For a picture of this size: the scale of `options`, or the one that Auto beside Output size picks.
            int32_t ScaleOf(srup_app::PixelSize source) const { return options.scaleAuto ? ScaleFor(source, options, scales) : options.scale; }
            // `options` for a picture that is made at `scale`; with training buckets, whose scale is not of the settings, as they are.
            srup_app::UpscaleOptions OptionsAt(int32_t scale) const
            {
                srup_app::UpscaleOptions o = options;
                if (o.scaleAuto) o.scale = scale, o.scaleAuto = false;
                return o;
            }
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
            srup_app::FileChoice file;
            bool simple = false;              // RemoteSetup::simple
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
            std::wstring key;                   // these six as in RemoteItem
            srup_app::UpscaleOptions options;
            srup_app::GpuSteps without;
            std::string colorLeftOut;
            srup_app::FileChoice file;
            bool simple = false;
            void TakeMade();
        };
        // A result to save. Without `held`: one whose job is in m_work and is only written. With an empty ticket it is there since
        // before, else it has just come.
        struct RemoteDone
        {
            uint64_t id = 0;
            srup_app::RunTicket ticket;
            std::shared_ptr<HeldRaw> held;
            srup_app::UpscaleOptions options; // these four: what it is saved with
            srup_app::GpuSteps without;
            std::string colorLeftOut;
            srup_app::FileChoice file;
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
            srup_app::PixelSize size;                // of the photo; 0: not read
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
        std::wstring ModelText() const; // RemoteSetup::model, as the settings are now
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
        bool AddToRemote(srup_app::PlannedPicture const& plan, RemoteSetup const& setup); // false: the run is ending, and nothing has changed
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
        bool Switched(uint64_t id) const;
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
        // `ids`: what is to be removed; `paid`: those of them with a paid result. `asked`: as in ClearThese.
        winrt::fire_and_forget AskToRemove(std::vector<uint64_t> ids, std::vector<uint64_t> paid, bool clear, bool asked);
        void RemoveAfterTouch(std::vector<uint64_t> ids, std::vector<uint64_t> paid, bool clear, bool asked);
        bool UnsavedRented(uint64_t id = 0) const; // a paid result that is only in memory (0: of any picture)
        bool HoldsRented(uint64_t id) const;       // the same, or it is being written: its job is not given up
        bool AnyRentedKept() const;                // the same, of any picture: the queue is added to, not replaced
        static std::wstring GpuStepsText(srup_app::GpuSteps steps);
        srup_app::GpuSteps GpuStepsNow(); // of the settings
        void StopRemoteRun();
        void FinishRemoteRun();
        void UpdateRemoteUi();
        void UpdateRemoteStatus(srup_app::RunState const& state);
        std::wstring RemoteLineText(srup_app::RunState const& state, std::wstring& tip) const; // what the rented GPU does; `tip`: its details
        std::wstring RemoteCostText(srup_app::RunState const& state) const;                    // the second line
        int64_t RemoteTilesMade() const;
        void SetRemoteStatus(std::wstring const& text, std::wstring const& tip);
        void ClearRemoteStatus();
        void UpdateRentBar(srup_app::RunState const& state);

        // A run that this PC and a rented GPU share (MainWindow.Split.cpp; which picture goes where: SplitRun.h). It is a run here and one there
        // at the same time: this PC takes pictures from the other's, and gets those back that were not done there.
        struct Split
        {
            struct Picture
            {
                std::shared_ptr<RemoteSetup const> setup; // it is made with these here too, whatever is chosen meanwhile
                srup_app::PlannedPicture plan;
                uint64_t order = 0; // the rented GPU's
            };
            std::map<uint64_t, Picture> pictures; // all of the run
            uint64_t lastOrder = 0;
            std::set<uint64_t> here;          // those that this PC has, or has done
            std::map<uint64_t, size_t> letGo; // taken from the rented GPU, and its word on that has not come yet
            std::set<uint64_t> failedThere;   // this PC has them, and they do not go back: that would be paid for twice
            srup_app::SplitPace pace;
            std::chrono::steady_clock::time_point begun = std::chrono::steady_clock::now();
            bool loaded = false;                   // the model is, here
            size_t good = 0, all = 0, skipped = 0; // how this PC's part has ended
            std::wstring there;                    // and the rented GPU's
            double Seconds() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count(); }
        };
        // `here`: those that only this PC can make, for BeginSplit. `estimate`: of the offer that was agreed to.
        std::unique_ptr<Split> MakeSplit(RemoteSetup const& setup, std::vector<PlannedItem> const& plans, srup_app::VastEstimate const& estimate,
                                         srup_app::PaidKeys const& replace, std::vector<uint64_t>& here);
        void BeginSplit(std::vector<uint64_t> here);
        bool SplitHere() const { return m_split && m_running; } // this PC still has a part in it
        // Of a picture that this PC is to make, or makes; `done`: also when it has. nullptr: the settings are the user's, as they are now.
        RemoteSetup const* SplitSetup(uint64_t id, bool done = false) const;
        srup_app::UpscaleOptions SplitOptions(uint64_t id, RemoteSetup const& shared) const; // those of it for this picture
        bool SplitTakes(size_t slots);
        bool SplitTakesIt(uint64_t id);
        bool SplitRetakes(uint64_t id) const; // whether this PC upscales what the rented GPU gives back
        bool SplitAppend(uint64_t id);
        bool SplitCanGoBack(uint64_t id);
        void SplitGoesBack();
        void SplitPump();
        void SplitProgressHere(srup_app::QueueItem const& item);
        void SplitProgress(uint64_t id, RemoteItem const& r);
        static double SplitMade(RemoteItem const& r);
        static double SplitArrived(RemoteItem const& r);
        double SplitSecondsHere(uint64_t id) const;
        bool SplitBusyHere() const;
        void CountSplitHere();
        static std::wstring SplitEndText(Split const& split);
        void UpdateSplitStatus();
        void SizeStatusLine();
        winrt::fire_and_forget AskToForget(int64_t id, std::string label); // `id` 0: not known
        void PaceRemoteTimer(srup_app::RunState const& state);
        void StartRemoteTimer(bool often);
        void ShowStartNote(std::wstring text, bool crash);
        void ShowProblem(std::wstring const& text, Microsoft::UI::Xaml::Controls::InfoBarSeverity severity, srup_app::RunProblem const& problem);
        void OpenRemoteSettings() { OpenSettings(false, false, {}, true); }
        bool LetClose();     // every question before the window closes, in one order; false: it stays, for now
        bool RequestClose(); // the last of them: what a rented GPU still costs, and paid results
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
        void UpdateSmallFacesUi(); // Small face fix: the same (MainWindow.SmallFaces.cpp)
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
        srup_app::BwMeasure Measured(ItemWork& w);
        bool PaintedFromGrey(ItemWork& w);
        srup_app::TreatedAs Treated(ItemWork& w, srup_adapter_info const& painter);
        bool PaintSeesGrey(ItemWork& w, srup_adapter_info const& painter);
        void UpdateTreatAs();
        std::optional<srup_app::BwMeasure> MeasuredShown();
        std::optional<srup_app::Adapters::Entry const*> LinesShown();
        std::optional<srup_app::Adapters::Entry const*> LinesChosen();
        std::shared_ptr<srup_app::LookPalette const> m_palette; // of the look chosen, as the Touch-up panel shows it
        int32_t HintStrength();
        bool m_hintHasStrength = true; // as was known last
        // The photo shown, measured from its picture on screen: for what is said of it before there is a job (MeasuredShown).
        std::weak_ptr<srup_app::ImagePyramid const> m_measuredOf;
        std::optional<srup_app::BwMeasure> m_measuredShown;
        void AddPaint(srup_app::ColorStep& color, ItemWork& w, srup_app::Engine::Fields const& paint, srup_app::ChromaMap const& overlay, srup_app::UpscaleOptions const& o);
        std::wstring SignalFolder() const;
        std::wstring StyleFolder() const;
        std::wstring SelectionFolder() const;
        // The selection model, which Fill needs: the newest version in that folder, looked for when first asked and remembered until
        // a download, or the next look at the models folder (RescanModels: also when Settings closes). UI thread.
        bool HasSelectionModel() const;
        std::wstring const& SelectionModelFile() const; // its path; "" when there is none
        void RenewSelectionModel();
        void OnSelectionModelChanged();
        void RenewColorChoice(); // once: a choice of an earlier version
        static std::wstring EarlierMethodName(std::string id);
        void OnToneChanged();
        // The colour adapter of a file: the one selected. A file whose job is greyed keeps one of that kind when something else
        // is chosen during its run (OptionsFor). And the guided colorizer that `o` mean, when it can run.
        srup_app::Adapters::Entry const* AdapterFor(uint64_t id);
        srup_app::Adapters::Entry const* GuidedIn(srup_app::UpscaleOptions const& o) const;
        double PaintStrength(ItemWork& w, srup_adapter_info const& painter, srup_app::UpscaleOptions const& o);
        double AdapterWeight(srup_app::UpscaleOptions const& o, srup_app::Adapters::Entry const& adapter, ItemWork& w);
        srup_app::Adapters::Entry const* GuidedPass(uint64_t id);
        void ReleaseColorizer();
        // Skin tones (MainWindow.Skin.cpp)
        void LoadSkinFinder();
        void ReleaseSkinFinder();
        srup_app::SkinWork SkinFor(uint64_t id);
        srup_app::SkinStep SkinShown(uint64_t id, srup_app::PostOptions const& post);
        void UpdateSkinNote();
        // Small face fix (MainWindow.SmallFaces.cpp)
        std::wstring RedEyeNote(ItemWork const& w) const;
        bool WantsSmallFaces(uint64_t id);
        bool SmallFacesHere(uint64_t id);
        std::shared_ptr<srup_app::SmallFaces const> SmallFacesOfRecord(uint64_t id);
        std::shared_ptr<srup_app::SmallFaces const> SmallFacesOf(uint64_t id, bool look = true);
        bool SmallFacesWait(uint64_t id, bool look = true);
        void SmallFacesDrawn(uint64_t id, std::shared_ptr<srup_app::SmallFaces const> const& of, std::vector<srup_app::RedrawnCutPtr> windows);
        void SmallFacesChanged(uint64_t id);
        void LookForFaces(uint64_t id, PhotoFaces& f, std::vector<srup_app::RedrawnCutPtr> windows, double enlarged);
        // The Restore brush and the small faces on the picture (MainWindow.Redraw.cpp).
        enum class RedrawNext { Nothing, Comes, Draw, Soft }; // nothing is missing; something is made or looked for; places are to be drawn; soft parts are to be made
        enum class RedrawKind { Strokes, Soft, Faces };       // in the order in which they are done
        struct RedrawRun // what is under way on the card: one for all kinds, so that nobody has to ask twice
        {
            RedrawKind kind = RedrawKind::Strokes;
            uint64_t item = 0;
            std::shared_ptr<srup_app::EngineJob> job;
            std::wstring wish;
            std::vector<srup_app::RedrawKey> keys;          // as they were asked for
            std::vector<srup_app::RedrawKey> left;          // still to come, one for each place
            size_t total = 0;                               // the places, with those that were there before. Soft: tiles at 2x, 0 while it is not known which, ...
            size_t tiles = 0;                               // ... and so many of these are there
            size_t Done() const { return kind == RedrawKind::Soft ? std::min(total, tiles) : total - std::min(total, left.size()); }
        };
        std::wstring RedrawWishOf(uint64_t id, bool look = true);
        static std::wstring DrawnWith(ItemWork const& w); // the settings that its drawings are known again by (RedrawKey)
        static std::wstring FacesMadeWith(ItemWork const& w); // the same with the touch-up of its photo: what the second search looked through
        static bool SecondStale(ItemWork& w);
        static bool CoveredElsewhere(ItemWork const& w);
        static std::wstring StrokeWords(ItemWork const& w); // how RedrawWishOf begins
        bool RedrawLacks(uint64_t id, bool look = true);
        // The soft parts of a 4x result (SoftRun.h).
        srup_app::SoftWish SoftWishOf(uint64_t id, bool look); // of a stroke the hash alone, which is enough for the words. `cells`: SoftRun::Request
        srup_app::SoftStand SoftStandOf(uint64_t id, bool look = true);
        std::shared_ptr<srup_app::SoftOutcome const> SoftKnownOf(uint64_t id, bool look = true); // for the layer; nullptr: nothing is known, or nothing asked for
        std::shared_ptr<srup_app::SoftLayer const> SoftLookOf(uint64_t id, bool look = true); // ItemWork::softLook, while it is to be seen
        void DropSoftLook(ItemWork& w, uint64_t id); // once what is known tells more
        void LeaveSoftOut(uint64_t id); // there is no memory for it: as after a failure
        bool SoftFailed(uint64_t id) { return SoftStandOf(id, false) == srup_app::SoftStand::Failed; }
        void StartSoft(uint64_t id);
        void OnSoftEnded(std::shared_ptr<RedrawRun> const& run, srup_app::SoftEnd end, srup_app::EngineError const& e);
        void OnSoftNotLaid(uint64_t id, uint64_t job, uint64_t generation); // on the picture shown
        bool SoftBreaks(uint64_t id, uint64_t job); // they could not be laid on a job's result: it goes on without any. false: that job is gone
        bool TakesTurn(uint64_t id);
        std::vector<size_t> StrokesMissing(uint64_t id) const;
        RedrawNext SyncRedraw(uint64_t id);
        void MakeLayer(uint64_t id, ItemWork& w, std::wstring const& wish);
        void OnLayerMade(uint64_t id, std::shared_ptr<ItemWork::RedrawMaking> const& making, std::shared_ptr<srup_app::RedrawLayer const> layer,
                         std::vector<srup_app::TouchActionPtr> const& tooLarge);
        void LayRedrawn(uint64_t id, std::shared_ptr<srup_app::RedrawLayer const> layer, bool goesOn = false);
        static bool LayerComes(ItemWork const& w);
        void RenewSecond(uint64_t id);
        void GoOnRedraw(uint64_t id);
        void StepRedraw(uint64_t id);
        void WithRedraw(uint64_t id, std::function<void(srup_app::EngineError const&)> then, bool ofRun = false);
        std::vector<size_t> RedrawMissing(uint64_t id, bool all) const;
        bool RedrawsAll(uint64_t id) const; // whatever part of it is in view
        void StartRedraw(uint64_t id, bool all);
        void OnRedrawn(std::shared_ptr<RedrawRun> const& run, size_t place, srup_app::RedrawnCutPtr const& cut);
        void OnRedrawEnded(std::shared_ptr<RedrawRun> const& run, srup_app::EngineError const& e, std::vector<size_t> const& failed);
        void RedrawFails(uint64_t id, std::wstring const& wish, srup_app::EngineError e);
        bool RedrawWaited(uint64_t id) const; // 0: any
        void TellRedraw(uint64_t id, srup_app::EngineError const& e);
        void StopRedrawRun(uint64_t id); // 0: whichever
        void CancelRedraws(bool ofRun); // whoever waits for the run, or a Save as and a Copy
        void EndRedrawOfRun(); // the run has ended: a Save as or a Copy goes on waiting
        void StopRedraw(uint64_t id);
        void NextRedraw(); // a moment later: the card is free for whoever waits
        void DropStaleRedraws();
        double FarFromView(uint64_t id, srup_app::EngineJob const& job, srup_rect const& r) const;
        void TilesForRedraw(uint64_t id, std::vector<int32_t>& wanted);
        void ShowRedrawn();
        void ShowRedrawnSoon(); // together with those that come within the next second
        void ShowLaid();
        std::wstring RedrawText(uint64_t id, std::wstring const& name);
        bool RedrawProgress();
        std::wstring RedrawNote(uint64_t id, ItemWork const& w);
        bool RedrawOfOtherModel(uint64_t id, ItemWork const& w); // it has places to redraw, for a model that is not the one chosen now
        bool OfThisModel(ItemWork const& w) const; // its job is of the model chosen now
        bool StrokesLeftOut(ItemWork const& w); // the brush was used, and with this model or card nothing can be redrawn
        std::shared_ptr<srup_app::RedrawStore> m_redrawStore = std::make_shared<srup_app::RedrawStore>();
        std::unique_ptr<srup_app::Redrawer> m_redrawer; // set with the engine, ...
        std::shared_ptr<srup_app::SoftCard> m_softCard; // ... and so are these
        std::unique_ptr<srup_app::SoftRun> m_softRun;
        std::wstring m_softNeedsModel; // what was asked of it last without a model, and needs one (SoftWishText)
        std::shared_ptr<RedrawRun> m_redrawRun;
        srup_app::RedrawWaiters m_redrawWaiters; // a Save as, a Copy or the run
        bool m_redrawNextDue = false;            // NextRedraw is on its way
        bool m_redrawOwed = false;               // the photo shown had to let another file go first
        std::shared_ptr<srup_app::RedrawLayer const> m_redrawnShown; // what the "after" side has of it, or gets from the patches under way
        Microsoft::UI::Dispatching::DispatcherQueueTimer m_redrawnTimer{nullptr};
        std::vector<uint64_t> m_laid;                                // the strokes that need no mask on the "after" side
        std::set<uint64_t> m_tooLargeTold;                           // strokes: said once
        srup_app::Adapters::Entry const* ToneAdapter(srup_app::UpscaleOptions const& o) const;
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
        // For its tones, or its paint, or its touch-up, or to be made again with other tiles (EngineJob::PlanStands): no tiles before. And
        // whether the passes for the first two have been made.
        static bool InputWaits(ItemWork const& w)
        {
            return (!w.toneId.empty() && !w.toned) || (!w.paintId.empty() && !w.painted) || TouchWaits(w);
        }
        // (The strokes of the Restore brush are not in its photo.)
        static bool TouchWaits(ItemWork const& w) { return !srup_app::SamePhoto(w.touch, w.touched) || w.strength != w.strengthIn || w.strokesId != w.strokesIn; }
        static bool JobWaits(ItemWork const& w) { return w.job && (InputWaits(w) || !FirstJob(w)->PlanStands()); }
        // For nothing but another touch-up: its picture is much the same.
        static bool OnlyTouchWaits(ItemWork const& w)
        {
            return JobWaits(w) && TouchWaits(w) && (w.toneId.empty() || w.toned) && (w.paintId.empty() || w.painted) && FirstJob(w)->PlanStands();
        }
        bool InputsReady(uint64_t id, ItemWork const& w);
        // Sees to it that the job of `id` is of the photo with its tones recovered, and has the tiles it is to have: the pass, if
        // it is still to be made, then HealJob, the job made anew on a worker thread. `then` runs on the UI thread.
        void WithTones(uint64_t id, std::function<void(srup_app::EngineError const&)> then, bool ofRun = false);
        void HealJob(uint64_t id, std::function<void(srup_app::EngineError const&)> then = {});
        void OnJobHealed(uint64_t id, std::shared_ptr<Healing> const& healing, std::shared_ptr<srup_app::EngineJob> const& job,
                         srup_app::InputEdits const& edits, std::shared_ptr<srup_app::TouchedPicture const> const& touched,
                         srup_app::TileStore::Taken const& taken, srup_app::EngineError const& e);
        srup_app::Adapters::Entry const* RestorePass(uint64_t id, bool now = false);
        std::vector<Pass> PassesFor(uint64_t id, bool now = false);
        bool NeedsPass(uint64_t id);
        int32_t PassSteps(uint64_t id);
        std::string ColorKey(uint64_t id, std::string const& adapter, bool lines = true); // of ItemWork::chroma, parts, overlay and fields
        static int32_t PassCreativity(srup_app::UpscaleOptions const& o); // the Creativity a picture is made with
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
        srup_app::PostOptions PostBeforeSkin(uint64_t id, bool wait, double const* contrast = nullptr); // `contrast`: in place of the one that is set
        // The options for one file: the settings', or for a video only what its job applies (VideoFrameOptions). A file whose job
        // is greyed keeps its colorizer (AdapterFor).
        srup_app::UpscaleOptions OptionsFor(uint64_t id);
        // The tiles a file of this size will take with the current settings (0 when unknown or skipped).
        bool IsVideo(uint64_t id) const; // a file of the list
        int32_t PlannedTiles(uint64_t id, srup_app::PixelSize source) const;
        // Several passes (Sizes.h: EarlierPasses).
        std::function<srup_app::EngineError(std::shared_ptr<srup_app::EngineJob> const&, int32_t, int32_t)> EarlierRunner(uint64_t id, std::shared_ptr<std::atomic<bool>> const& stop);
        static srup_app::EngineImage RunEarlierPasses(PrepareRequest const& request, srup_app::PixelSize source, srup_app::EngineImage input, int32_t& tiles,
                                                      srup_app::EngineError& error);
        void OnEarlierTiles(uint64_t id, int32_t done);
        bool StopEarlierPasses(uint64_t id);
        int32_t EarlierTiles(srup_app::PixelSize source, srup_app::UpscaleOptions const& o) const;
        static uint64_t MemoryOf(srup_grid const& g); // host memory for a picture upscaled by this plan, from nothing to its file
        srup_tiling TilingFor(srup_app::PixelSize input, int32_t scale, bool video) const;
        bool TilesInstead(uint64_t id, srup_app::EngineError const& e); // true: it is to be run again
        static void NoteTilesInstead(std::string const& text);
        // The grid of the shown file: its job's when there is one for the current settings, else the planned one.
        // `first`: that of 16x's first pass, without tiles for another scale.
        bool CurrentGrid(srup_grid& grid, srup_grid* first = nullptr) const;
        // Auto with a copy of the folder tree: a line in the copy's report (Report.h).
        void AppendReport(uint64_t id, char const* status, std::wstring const& note);
        static std::wstring AutoDetail(srup_app::InputPlan const& plan);
        static void DropJob(ItemWork& w);
        void DropStaleJobs(bool keepDone = false); // keepDone: finished upscales of other files that are in no file yet stay
        void StartRun() { StartRun(RunAnswer()); }
        void StartRun(RunAnswer const& answer);
        void BeginRun(std::vector<uint64_t> ids, std::wstring const& notice);
        void BeginHere(std::vector<uint64_t> ids);
        void RunItemsWait(bool paid);
        bool TreeCopyRefused(std::vector<uint64_t> const& ids); // and says why
        // Copy of the folder tree: refuses a run that would write inside a source tree (false, message shown), marks
        // the files whose result is already there as done and those with a taken result name as not upscaled, and
        // leaves in `ids` the files to upscale. `done`: those that are done, also from before a question (they are no longer in
        // `ids`). `notice` gets what to tell about it.
        bool PlanTreeCopyRun(std::vector<uint64_t>& ids, std::wstring& notice, std::set<uint64_t>& done);
        std::wstring ResultPathFor(srup_app::QueueItem const& item, std::set<std::wstring>& reserved, bool ultra = false) const;
        void CopySidecarsLater(std::vector<std::pair<uint64_t, std::vector<std::wstring>>> work);
        void ReportSidecars(uint64_t id, srup_app::SidecarCopy const& copy);
        void PumpRun();
        void PrepareAhead(uint64_t id);
        void ReadRunSizes();
        bool InFlight(uint64_t id) const;
        void ReleaseWork(uint64_t id);
        void FreeUnseenWork();
        void RunItem(uint64_t id);
        void OnRunTile(uint64_t id, srup_tile_result const& t, bool fullRun, uint64_t job = 0); // job: its Id(), of a preview
        void OnRunDone(uint64_t id, uint64_t generation, srup_app::EngineError const& e);
        bool FileFailed(srup_app::QueueItem& failed, srup_app::EngineError const& e);
        void CancelRun();
        void FinishRun(bool cancelled, bool stopped = false);
        std::wstring SecondsPerTileKey(int32_t scale) const; // scale: the job's (in Auto, each picture's own)
        double SecondsPerTile(int32_t scale) const;
        double SecondsPerTile(srup_grid const& last, srup_grid const& first) const; // of two passes with scales of their own the average
        double SecondsPerJobTile(uint64_t id) const;
        int32_t JobScale(uint64_t id) const;  // the scale of the file's job, else the one set
        double SecondsPerWrite() const;       // this session's average time to write a result, 0 before the first
        void UpdateRunProgress();
        std::vector<srup_app::ProgressFile> RunFiles();
        std::wstring RunLine(srup_app::ProgressCount const& p, size_t nameLength, bool withTime); // empty: nothing to say now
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
        bool WriteWithoutSoft(uint64_t id, uint64_t pendingId, std::wstring const& path, std::wstring const& key, srup_app::OutputFormat format, bool saveAs, uint64_t job);
        void OnResultWritten(uint64_t id, uint64_t pendingId, std::wstring const& path, std::wstring const& key, srup_app::EngineError const& e, bool saveAs, bool whole,
                             srup_app::SidecarCopy const& sidecars);
        void TakeWritten(uint64_t id, uint64_t pendingId, std::wstring const& path, std::wstring const& key, srup_app::EngineError const& e, bool saveAs, bool whole,
                         srup_app::SidecarCopy const& sidecars); // OnResultWritten's
        bool CanSaveCurrent() const;
        static std::wstring DurationText(double seconds);
        static double TileCost(srup_grid const& g); // of one of its tiles, against one of 1024 x 1024
        void SyncAfter();
        // keepShown: the old side stays until the new patches cover it; recolor: first the instant answer from
        // m_afterPlain (PostRecolor), then the exact patches.
        void ResyncAfter(bool keepShown = false, bool recolor = false);
        void RefreshAfterStats(); // AdaIN: measured again when tiles have come since
        // The instant answer to other colours: the part in view, or with `all` the rest after it, band by band.
        void PostRecolor(bool all = false);
        void RecolorRows(uint64_t run, uint32_t y0);
        void RecolorPart(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, std::function<void()> then = {});
        // The shown file once every tile is there: what the patches so far could not have is composed now.
        void ResyncComplete(uint64_t id);
        void ShowSavedResult(uint64_t id, std::wstring const& path, srup_app::TouchStatePtr saved);
        void ComposeAfter(uint64_t id, srup_rect changed);
        void ComposeAfter(uint64_t id, std::vector<srup_rect> changed, bool over = false); // several tiles at once
        // A finished part is laid into the picture by a thread of its own, one after the other, and then told to the viewer (PartLaid). `then`: once it is there.
        void OnAfterPatch(uint64_t generation, std::shared_ptr<srup_app::AfterPatch> patch, std::function<void()> then = nullptr);
        void LayParts();
        struct PartToLay
        {
            uint64_t generation;
            std::shared_ptr<srup_app::AfterPatch> patch;
            std::function<void()> then;
        };
        void PartLaid(srup_app::Laying const& of, srup_app::Laid const& laid);
        bool m_laying = false; // the first of these is with the thread
        std::deque<PartToLay> m_partsToLay;
        void OnPostOptionsChanged(bool now = false); // now: a list's choice, not a slider being dragged
        void OnJobOptionsChanged();
        void RequestPreview();
        void StopPreview(bool redraw = true); // redraw: the places being redrawn for the preview too
        void UpdatePreview();
        bool PreviewUnderWay() const;
        bool RedrawComes(); // its places are being got ready, and nobody has said to hold
        void HoldPreview();
        std::wstring PreviewView() const;
        size_t RoomForPreview(srup_grid const& g) const;
        int32_t TilesUnderView(std::vector<int32_t>* wanted, int32_t* done = nullptr);

        // A dropped upscaled picture (MainWindow.Restore.cpp).
        void OnResultDropped(DroppedResult d, bool append); // append: it joins a queue that has files, as in AddPaths
        void ApplyDroppedSettings(uint64_t id, std::optional<srup_app::SettingsStep> const& undoTo = {}); // what its Undo goes back to; none: what is there now
        int32_t ModelOf(srup_app::RecordSettings const& r) const; // in the list, or -1
        void ApplyOfferedSettings(uint64_t id, std::optional<srup_app::SettingsStep> const& undoTo = {});
        void UndoRestore();
        void UseAsSource(uint64_t id); // asks before an unsaved touch-up is lost
        void SourceIs(uint64_t id);    // the dropped result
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
        void RemoveItem(uint64_t id); // asks before a paid result or an unsaved touch-up is lost
        void RemoveNow(uint64_t id, std::vector<uint64_t> const& agreedPaid = {}); // agreedPaid: whose paid results may go
        void ClearAll();
        std::vector<uint64_t> IdsToClear();
        void ClearThese(std::vector<uint64_t> ids, bool asked); // asked: the touch-ups that are lost by it were named too
        size_t UnsavedHere() const; // results made on this PC that are only in memory
        winrt::fire_and_forget AskToClear();
        bool AgreedToLoseUnsaved(); // asks at the close of the window; true: nothing is lost, or it may be
        void FocusQueue();
        void ClearQueue(std::vector<uint64_t> const& ids, std::vector<uint64_t> const& agreedPaid = {}); // agreedPaid: as in RemoveNow
        winrt::hstring StateText(srup_app::QueueItem const& item) const;

        // Viewer (milestone 3)
        enum class ViewCursor { None, Arrow, Zoom, Open, Closed, Cross, Pick, Busy };
        void SetupViewer();
        void RequestRender();
        void AskFrame(); // the frame itself, not told by anything that has changed
        void FrameAfter(srup_app::ViewRenderer::Next next);
        Microsoft::UI::Dispatching::DispatcherQueueTimer m_soonTimer{nullptr};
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
        struct SelectionFound
        {
            std::wstring path; // "" when there is none
            std::string id;
        };
        mutable std::optional<SelectionFound> m_selectionModel; // Fill; empty until its folder is looked at (SelectionModelFile)
        std::vector<std::string> m_colorModelIds;             // the Color model list's ids by index ("" for a heading, "?..." for a download)
        std::wstring m_colorListKey;                          // what the list holds now (UpdateColorUi)
        winrt::hstring m_smallFacesTip;
        std::wstring m_colorModelTip; // of the closed list: what the chosen entry is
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
        srup_app::PageView m_page;                          // the project's page of signals, styles and the selection model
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
        // By item too, but the user's own work: it stays when the memory of `m_work` is given back, and goes with the photo.
        mutable std::unordered_map<uint64_t, srup_app::TouchStatePtr> m_touchUps;
        // The touch-up in the photo's last result (`known`: there is one from this session), and in the last one that was written to a file.
        struct TouchResult
        {
            bool known = false;
            srup_app::TouchStatePtr last;  // of the last result: written, also by Save as, or finished and not saved
            srup_app::TouchStatePtr saved; // of the one that the row points to (QueueItem::outputPath)
            srup_app::TouchStatePtr written; // in the last file, wherever it is
            srup_app::TouchStatePtr opened;  // in the saved picture that it was restored from last
            std::wstring writtenPath, openedPath; // these files: one that is written over has them no more
            srup_app::Engine::Fields answer; // the colors that the model gave for the strokes of `saved` (StrokeAnswer), and for what it was asked
            std::string answerKey;
            bool inside = false; // these strokes are in the colors of the photo (TouchMade::inside)
        };
        struct TouchWritten // what is in a result that is being written
        {
            srup_app::TouchStatePtr touch;
            srup_app::Engine::Fields answer;
            std::string answerKey;
            bool inside = false;
        };
        // What would be lost of the touch-ups, and the question before (MainWindow.TouchSave.cpp).
        struct TouchLoss
        {
            std::optional<uint64_t> only; // this photo; else all in the list
            bool closing = false;         // the program ends
            bool replaces = false;        // files that take the place of the list, also of those in progress
        };
        bool TouchUnsaved(srup_app::QueueItem const& item) const;
        std::wstring TouchesAtRisk(TouchLoss const& loss);
        winrt::fire_and_forget BeforeTouchLoss(TouchLoss loss, std::function<void()> then);
        bool MayClose();
        std::wstring RestoreTouch(uint64_t id, DroppedResult const& d);
        void UndoRestoredTouch();
        bool m_touchAsked = false, m_closeAnyway = false;
        std::function<void()> m_openAfter; // files to open that wait for the answer to another question
        std::optional<std::pair<uint64_t, srup_app::TouchStatePtr>> m_restoreTouch; // the photo and its touch-up before a saved picture brought its own
        void KeepAnswer(uint64_t id, TouchResult& result, srup_app::Engine::Fields answer, std::string key);
        void TakeAnswer(uint64_t id, ItemWork& w);
        std::vector<uint64_t> m_answersKept; // the photos with a TouchResult::answer, the newest last
        std::unordered_map<uint64_t, TouchResult> m_touchResults;
        std::unordered_map<uint64_t, TouchWritten> m_touchWriting; // by the number of the write
        std::unordered_map<uint64_t, srup_app::OutputSettings> m_outputWriting; // the same
        winrt::Microsoft::UI::Xaml::Controls::TextBox m_outputBox{nullptr}; // the part of OutputNumberCombo that is typed into; none before it had the focus
        int32_t m_outputShown = 0; // the number OutputNumberCombo was last given
        bool TouchToRun(srup_app::QueueItem const& item) const;
        bool TouchDiffers(srup_app::QueueItem const& item) const; // the same, whatever the Advanced button says
        // Of the picture shown: tiles of its touch-ups before this one, for undo and redo. Goes with the earlier versions.
        std::shared_ptr<srup_app::TileStore> m_undoTiles = std::make_shared<srup_app::TileStore>();
        Microsoft::UI::Dispatching::DispatcherQueueTimer m_touchTestTimer{nullptr};

        // Earlier versions of the picture shown (MainWindow.Versions.cpp).
        bool KeepsVersions(uint64_t id);
        bool SwitchVersion(uint64_t id);
        static bool Convert(Version& v, srup_app::UpscaleOptions const& to, std::wstring const& key, std::wstring const& base); // 4x to 16x or to Ultra, or back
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
            std::shared_ptr<srup_app::RedrawLayer const> redrawn; // as m_redrawnShown
        };
        std::vector<AfterSide> m_sides; // the oldest first; the one on screen is not among them
        void KeepSide();
        void GiveUpSides(size_t oldest);
        static bool PartThere(ItemWork const& w, uint64_t part);
        bool TakeSide(std::wstring const& signature, std::wstring const& place, std::wstring const& base, ItemWork const& w);
        bool ComposedTogether(uint64_t id);
        uint64_t HostMemoryToCome();
        uint64_t SoftToCome(uint64_t id); // the same for its soft parts alone
        static uint64_t MemoryToCome(Version const& v); // what one upscale can still take, to its saved result
        Microsoft::UI::Dispatching::DispatcherQueueTimer m_versionTimer{nullptr};

        // Undo and redo, and every change of a touch-up (MainWindow.History.cpp).
        srup_app::SettingsStep CurrentStep() const; // with Advanced off, of the options only those that are on screen
        srup_app::SettingsStep OwnStep(uint64_t photo) const; // Keep is that photo's
        bool StepsHere(); // the picture shown has undo
        // On a rented GPU the other photos can be edited meanwhile; those of the run cannot (TouchHeld).
        bool EditsOff() const { return m_closing || m_running || m_videoRunning || m_remoteClose.Closing(); }
        bool TouchHeld(uint64_t id) const; // it is in a run on a rented GPU, or its paid result is in no file yet: its touch-up stays as it is
        void OpenHistory(uint64_t id);
        void NoteStep();
        void StartStepTimer();
        void SettleSteps();
        void TakeStep(int32_t by);
        void ApplyStep(srup_app::SettingsStep const step);
        srup_app::TouchUp TouchSeen() const;
        bool EditTouch(srup_app::TouchUp next, std::optional<srup_app::StepName> slider = {}, srup_app::TouchChange how = srup_app::TouchChange::Stroke);
        void MoveTouch(srup_app::TouchUp next, srup_app::StepName slider);
        void SettleMoving(srup_app::TouchChange how = srup_app::TouchChange::Slider);
        void HoldTouch(srup_app::HeldChange change, srup_app::StepName slider = srup_app::StepName::None);
        void TakeMoving();
        void EndEdits();
        void ForgetTouch(uint64_t id);
        void ForgetTouches();
        // With Advanced off a list of its own, empty at first: the other waits as it is, and no step changes what is hidden.
        srup_app::EditSteps& Steps();
        void SettleHidden(); // around what the program puts right by itself: no step in the list that waits either
        void RenewSteps();
        srup_app::EditSteps m_steps, m_simpleSteps;
        struct MovingTouch
        {
            uint64_t item = 0;
            srup_app::TouchStatePtr state;
            srup_app::StepName slider{};
            bool down = false; // the left button was
        };
        std::optional<MovingTouch> m_touchMoving; // a slider on its way: the photo's touch-up (TouchOf) has it once it settles
        struct SliderNow // under the pointer (SliderHeld)
        {
            std::set<uint32_t> down; // the pointers
            bool held = false, mouse = false;
            bool moved = false; // since then: no tile is computed
        } m_slider;
        Microsoft::UI::Dispatching::DispatcherQueueTimer m_stepTimer{nullptr}, m_movingTimer{nullptr};

        // Touch-up in the viewer (MainWindow.TouchLive.cpp).
        void SetupTouchView();
        // Sliders of the options pane by the graphics card (MainWindow.Adjust.cpp).
        void SetupAdjust();
        std::wstring AdjustKey(srup_app::Adjusted slider);
        std::vector<srup_app::PostOptions> AdjustPosts(srup_app::Adjusted slider);
        void PrepareAdjust(srup_app::Adjusted slider);
        void ForgetAdjust();
        void OrderAdjust();
        void AdjustMade(srup_app::ViewRenderer::AdjustPlace const& of, std::vector<std::vector<uint32_t>> const& made);
        void AdjustMoves(srup_app::Adjusted slider);
        void ShowAdjust();
        void AdjustMadeWith(srup_app::UpscaleOptions const& o);
        void AdjustSettles();
        struct
        {
            srup_app::Adjusted slider = srup_app::Adjusted::None;
            std::wstring key;
            uint64_t number = 0; // of its pictures
            std::vector<srup_app::PostOptions> posts;
            std::shared_ptr<srup_app::EngineJob const> job;
            std::set<uint64_t> asked;
            double pixels = 0;
            bool refused = false, moved = false;
        } m_adjust;
        std::array<double, 5> m_adjustShown{}; // where they were when the "after" side was made
        std::shared_ptr<std::atomic<uint64_t>> m_adjustNewest = std::make_shared<std::atomic<uint64_t>>(0);
        std::unique_ptr<srup_app::SerialWorker> m_adjustWorker;
        Microsoft::UI::Dispatching::DispatcherQueueTimer m_adjustTimer{nullptr}, m_adjustHover{nullptr};
        srup_app::Adjusted m_adjustOver = srup_app::Adjusted::None;
        bool PaintTouch(srup_app::ViewLayer layer, srup_app::ImagePyramid const& picture, srup_app::SourceRect const& fills, int level, srup_app::PixelRect const& at,
                        uint8_t* to, size_t stride, bool masks = true, bool quick = false) const;
        srup_app::TouchShow::UnderAt UnderTouch() const;
        srup_app::ViewRenderer::LaterPaint PaintLater() const; // PaintTouch as it is now
        void RepaintTouch(srup_app::SourceRect const& changed, bool same = false); // `same`: as in ViewRenderer::Repaint
        void ClearTouchView();
        void PlaceTouch(srup_app::SourceRect const& region, srup_app::PixelSize input);
        srup_app::ViewPlace PhotoPlace() const;
        void SetStandIn(std::shared_ptr<srup_app::ImagePyramid const> picture, srup_app::SourceRect const& region, srup_app::TouchMade made = {}, bool first = false);
        static srup_app::TouchMade MadeOf(Version const& v);
        void AfterSettles();
        srup_app::LightOf ShownLight();
        void MeasureLight(srup_app::LightOf const& of);
        void ShowSliders();
        bool PhotoMoves() const;
        void SliderHeld(bool held, bool mouse = false, uint32_t pointer = 0);
        void SliderLetGo();
        void SliderMoves();
        srup_app::TouchStatePtr ShownTouch() const;
        srup_app::TouchPlace InputPlace() const;
        void DrawLayers();
        void DrawMasks(); // of the Restore brush
        std::pair<std::wstring, std::wstring> RedrawOff();
        bool RedrawWorks();
        std::wstring RestoreOffHere();
        int32_t ScaleShown();
        bool ToolDraws();
        srup_app::RedrawMethod RedrawMethodNow();
        void TellNewPaint();
        void OnLayersDrawn(uint64_t id, uint64_t number, uint64_t strokes, srup_app::StrokeLayers::Drawn const& drawn, std::vector<srup_app::TouchShow::New> paint);
        struct LayersWish
        {
            std::shared_future<srup_app::TouchDrawn> drawn;
            std::shared_ptr<void const> held; // let go: whoever asked does not wait any more
        };
        LayersWish LayersFor(uint64_t id, srup_app::TouchStatePtr const& touch, srup_app::Engine::Fields const& answer);
        void ShowTouch();
        srup_app::TouchPlace LivePlace() const;
        void BeginStroke(srup_app::ViewPoint at);
        void AddStrokePoint(srup_app::ViewPoint at);
        void DrawStroke();
        void EndStroke();
        void DropStroke();
        void DiscardStroke();
        void LeaveStroke();
        void PausePreview(srup_app::TouchChange how);
        bool PreviewPaused();
        void StartPreviewTimer(std::chrono::milliseconds wait);
        void PreviewAfterFrame();
        bool m_previewAfterFrame = false;
        srup_app::TouchShow m_touchShow;
        srup_app::RedrawVeil m_veil; // the masks of the Restore brush, on top of it
        struct MasksAsked            // the last ones that were to be drawn exactly
        {
            uint64_t item = 0, redraw = 0, strokes = 0;
            srup_app::TouchPlace place;
            std::shared_ptr<std::atomic<bool>> stop;
        } m_masksAsked;
        srup_app::DragPace m_dragPace;
        srup_app::FineTimer m_fineTimer; // while a pointer moves a slider (SliderMoves)
        std::optional<std::chrono::steady_clock::time_point> m_moveWaits; // the first move of a slider that no frame shows yet
        srup_app::SourceRect m_shownRegion;              // the part of the photo that is in the viewer
        double m_inputPixel = 1;                         // the side of a pixel of the job's input, on the photo
        srup_app::LightOf m_sourceLight;                 // of the photo itself, until there is an input
        std::shared_ptr<srup_app::PhotoLight> m_slidersLight, m_lightAsked; // the one m_touchShow's sliders go by, and the last to be measured
        std::unique_ptr<srup_app::SerialWorker> m_layersWorker;
        std::shared_ptr<srup_app::StrokeLayers> m_layers = std::make_shared<srup_app::StrokeLayers>(); // of that thread
        std::shared_ptr<std::atomic<uint64_t>> m_layersNewest = std::make_shared<std::atomic<uint64_t>>(0);
        struct LayersAsked // the last strokes that were to be drawn exactly
        {
            uint64_t item = 0, number = 0, strokes = 0, local = 0;
            bool grey = false;               // as those on a photo that is colored from black and white (StrokesOnGrey.h)
            bool asked = false;              // the model gives their colors, ...
            srup_app::Engine::Fields answer; // ... and has done so
            std::vector<srup_app::TouchPaint> inside; // or the pictures have these in their colors
            srup_app::TouchPlace place;
            std::shared_ptr<std::atomic<bool>> stop;
            std::shared_ptr<std::atomic<int32_t>> wanted; // so many wait for them: they are not left out for newer ones
            std::shared_future<srup_app::TouchDrawn> drawn;
        } m_layersAsked;
        struct StrokeNow // the one under the pointer
        {
            uint64_t item = 0;
            srup_app::TouchAction style;
            std::vector<srup_app::TouchPoint> points;
            size_t drawn = 0;           // so many of them are in m_live
            srup_app::TouchPlace place; // of m_live
            srup_app::ViewPoint last;
        };
        std::optional<StrokeNow> m_stroke;
        // From a move of a slider to the screen, for tests of the window: into the log (TouchNote).
        enum class MoveTime { Moved, Frame, Placed, Shown };
        void TimeMove(MoveTime at);
        std::array<std::chrono::steady_clock::time_point, 4> m_moveTimes{};
        bool m_moveTimed = false; // one is on its way
        std::chrono::steady_clock::time_point m_frameAsked{}; // RequestRender, for FrameTimes.h
        srup_app::TouchLayers m_live;
        std::chrono::steady_clock::time_point m_previewNotBefore{}; // no tile before then: the user may go on
        bool m_previewDue = false;                                  // the timer runs for that, and there are tiles to compute
        uint64_t m_touchLineJob = 0;                                // of this job tiles were taken over from the one before, ...
        std::wstring m_touchLineView;                               // ... and in this view of it (PreviewView) so many were not
        int32_t m_touchLineChanged = 0;

        // The panel (MainWindow.TouchPanel.cpp).
        struct TouchHost;
        std::shared_ptr<TouchHost> m_touchHost; // (a shared one knows how to delete what is not known here)
        Microsoft::UI::Dispatching::DispatcherQueueTimer m_touchSave{nullptr}; // the values it remembers, into the settings file
        void ShowTouchLook(srup_app::TouchLook const& look, srup_app::TouchBlock why);
        void ShowTouchState(srup_app::TouchPaneState state, srup_app::StepName back, srup_app::StepName again);
        void StepBrush(int32_t by, bool feather);
        void TakeTypedValue();
        void LeaveTouchPanel();
        void GivePickedColor(srup_app::Rgb8 color);
        void LeavePicker();

        // Fill (MainWindow.Fill.cpp).
        bool FillReady() const;
        srup_app::ObjectFinder::Where FinderWhere() const;
        void SyncFill();
        void FillAt(srup_app::ViewPoint at);
        void FindObject(srup_app::FillClick click);
        void OnFillAnswer(uint64_t number, srup_app::FoundAreas const& areas, srup_app::EngineError const& error);
        bool OnObjectFound(srup_app::FillClick const& click, srup_app::FoundAreas const& areas, srup_app::EngineError const& error);
        void TakeFillAnswers();
        srup_app::TouchUp TouchWithFills() const;
        bool DropFills();
        std::shared_ptr<srup_app::ObjectFinder> m_objects;         // set with the engine
        std::unique_ptr<srup_app::SerialWorker> m_fillWorker;
        bool m_fillForLines = false; // it is there for the brush, which asks it what thing a stroke is on (Engine::ThingsOnWorker)
        std::shared_ptr<srup_app::ImagePyramid const> m_fillPhoto; // the one it was last asked to look at; nullptr: the network is not wanted
        std::shared_ptr<std::atomic<uint64_t>> m_fillNumber = std::make_shared<std::atomic<uint64_t>>(0); // of the last time it was asked that
        srup_app::FillsFound m_fillsFound;
        srup_app::FillClicks m_fills{m_fillsFound}; // that wait for their object, all on the photo shown
        struct FillAnswer
        {
            uint64_t number;
            srup_app::FoundAreas areas;
            srup_app::EngineError error;
        };
        std::vector<FillAnswer> m_fillAnswers; // that came during a stroke
        uint64_t m_heldMoved = 0;              // when a slider of the hint color moved with Hold while a click waited, in GetTickCount64
        srup_app::StepName m_heldSlider = srup_app::StepName::None; // which one; None: something else was chosen since
        struct FillPress
        {
            uint64_t ms = 0, item = 0;
            srup_app::ViewPoint at;
            srup_app::HintColor color;
            int16_t light = -1;
            int32_t strength = 0, area = 0;
        };
        std::optional<FillPress> m_fillPress; // the last click, for the second one of a double-click

        // The tools, and the state of the panel (MainWindow.TouchTools.cpp).
        srup_app::TouchBlock TouchBlocked();
        void UpdateTouchUi();
        srup_app::ViewTool ActiveTool() const;
        void ToolChosen(srup_app::ViewTool tool, bool byPointer);
        void SetupTools();
        bool TextHasFocus() const;
        bool SpaceMovesPhoto();
        srup_app::PointerNow PointerOf(Microsoft::UI::Input::PointerPoint const& point, bool ctrl);
        srup_app::ToolGesture::Do Act(srup_app::ToolGesture::Answer const& answer, srup_app::ViewPoint at);
        srup_app::ToolGesture::Do ToolPressed(srup_app::PointerNow const& p);
        bool ToolMoved(srup_app::PointerNow const& p);
        bool ToolMoved(Microsoft::UI::Xaml::Input::PointerRoutedEventArgs const& e);
        bool ToolReleased(srup_app::PointerNow const& p);
        void ToolLost(uint32_t id, bool canceled);
        bool UpdateToolPointer();
        void PlaceRing(srup_app::RingSize const& size);
        void ChangeView(std::function<void(srup_app::ViewState&)> const& change);
        std::optional<srup_app::Rgb8> ColorAt(srup_app::ViewPoint at) const;
        void PickColor(srup_app::ViewPoint at);
        srup_app::ToolGesture m_gesture;
        srup_app::ViewTool m_tool = srup_app::ViewTool::Move, m_toolBefore = srup_app::ViewTool::Move; // before: the last one that was no eyedropper
        std::optional<srup_app::TouchLook> m_touchLook; // the panel as it is
        bool m_wasUnderWay = false;                     // the preview (UpdateRunEstimate)
        srup_app::TouchBlock m_touchWhy{};
        bool m_imageFailed = false; // the photo shown could not be decoded, or is too large
        srup_app::ViewPoint m_pointerAt;
        bool m_pointerOver = false, m_panKey = false; // the pointer is over the viewer; Space is held
        Microsoft::UI::Xaml::Controls::Canvas m_ringHost{nullptr};
        Microsoft::UI::Xaml::Media::TranslateTransform m_ringAt{nullptr};
        std::array<Microsoft::UI::Xaml::Shapes::Ellipse, 4> m_ring{nullptr, nullptr, nullptr, nullptr}; // twice the brush, twice where its feather begins
        srup_app::RingSize m_ringSize;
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
        std::optional<srup_app::SettingsStep> m_restoreAfterScanUndo;
        std::optional<srup_app::SettingsStep> m_restoreUndo;
        uint64_t m_restoreUndoOf = 0; // the photo whose Keep is in it
        bool m_restoreShown = false; // the message on screen is the one with this Undo
        uint64_t m_restoreOffer = 0; // opened with Advanced off, it has more settings, or a touch-up: offered when Advanced is turned on (0 = none)
        std::shared_ptr<srup_app::ImagePyramid> m_after; // the viewer's "after" side of the current file
        std::shared_ptr<std::atomic<uint64_t>> m_afterGeneration = std::make_shared<std::atomic<uint64_t>>(0);
        std::shared_ptr<srup_app::ColorStats> m_afterStats = std::make_shared<srup_app::ColorStats>();
        int32_t m_afterStatsTiles = 0; // the tiles present when m_afterStats was last started (UI thread)
        std::wstring m_afterSignature;
        std::wstring m_afterPlace; // the picture and its size on screen
        std::wstring m_afterBase; // its part before the operations: same file, same job but for its strokes, same displayed size
        uint64_t m_afterJobId = 0; // and the job (EngineJob::Id)
        uint64_t m_afterSettled = 0;  // the job whose strokes are in all of it that has tiles (AfterSettles),
        int32_t m_afterSettledTiles = 0; // and how many those were
        void SyncAfterTiles();
        bool SavedShows(srup_app::QueueItem const& item, srup_app::TouchStatePtr* saved = nullptr) const;
        // The step from one job to that of another touch-up: the tiles whose place on screen is not the same.
        struct AfterStep
        {
            uint64_t from = 0, to = 0;
            std::vector<int32_t> changed;
        } m_afterStep;
        // The tiles that are still to come on screen with what lies around them (ComposeStale); those composed while one was missing that has a part in
        // it, and how many tiles there were when they were composed last; and whether all others were composed with every tile there.
        std::set<int32_t> m_afterStale, m_afterAgain;
        int32_t m_afterAgainTiles = 0;
        bool m_afterTogether = false;
        void StepAfter(srup_app::EngineJob const& from, srup_app::EngineJob const& shown, srup_app::EngineJob const& to, std::vector<int32_t> const& same);
        void ComposeStale(uint64_t id, bool last = false);
        void AfterIsWhole(bool whole);
        // The "after" side before Restore colors and Sharpen, at the displayed size, kept while Restore colors is on:
        // a change of the colour settings (or of Sharpen) recolours it at once, before the exact patches come.
        std::shared_ptr<srup_app::HostImage> m_afterPlain;
        std::shared_ptr<std::mutex> m_plainLock = std::make_shared<std::mutex>(); // the compositor's thread reads it (RecolorPart)
        srup_app::Beside m_partLayer{1}; // its thread lays the parts (LayParts)
        // Big copies are the compositor's thread's as well: the first task of a generation makes the one that is needed. A patch comes only when the
        // tasks before its own have ended, so of these none reads the side any more when it is written to.
        uint64_t m_nextAsked = 0; // in this generation
        bool AfterKept() const;   // for its version: what changes goes into a copy
        std::shared_ptr<srup_app::ImagePyramid const> AskForNext(); // the side to copy, or nullptr
        void TakeAfter(std::shared_ptr<srup_app::ImagePyramid> next);
        static winrt::fire_and_forget GiveBack(std::shared_ptr<void const> picture); // to free a large one takes milliseconds: not on this thread
        int64_t m_patchesDue = 0; // patches still to come: at 0 it is complete, and the "after" side as well
        srup_app::RecolorRun m_recolor;
        bool m_afterWhole = false; // apart from those, the "after" side has all it is to show (SyncAfter): it can be kept
        std::weak_ptr<srup_app::EngineJob> m_afterJob; // then: whose it is
        uint64_t m_afterPart = 0; // the unfinished colours it shows, as AfterSide::part
        // What the "after" side shows where no tile is computed yet: the source with the colours to come
        // (SyncAfterSource), and the picture and part of it that belongs to.
        std::wstring m_afterSourceKey, m_afterSourcePlace, m_afterSourcePart;
        std::shared_ptr<std::atomic<bool>> m_afterSourceStop; // set when the one being made is no longer wanted
        // What is on screen of it (SetStandIn), and which part of it lies over the photo's; `first`: it is the result of 16x's first pass.
        std::shared_ptr<srup_app::ImagePyramid const> m_standIn;
        srup_app::SourceRect m_standInRegion;
        bool m_standInFirst = false;
        struct StandInWork
        {
            std::shared_ptr<srup_app::ImagePyramid const> source;
            srup_app::SourceRect region;
            srup_app::ColorStep color;
            srup_app::SourceTouch touch;
            std::wstring place;
            srup_app::TouchMade made;
            uint64_t number = 0;
            bool first = false; // of the first pass's result
            srup_app::Engine::Fields colored; // the strokes in it are those of this coloring; nullptr: none, or `made` has them
        };
        void MakeStandIn(StandInWork work);
        uint64_t m_standInAsked = 0, m_standInShown = 0; // numbers of these
        std::wstring m_plainKey; // what m_afterPlain holds: m_afterBase with Fidelity and Color fix; empty = nothing usable
        std::wstring m_afterLooks; // what colors it has, whatever the sliders of the options do to them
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
        bool m_touchPanelOpen = false;

        srup_app::Queue m_queue;
        srup_app::ExtensionSet m_extensions;      // what Windows can decode, read once at start
        Windows::Foundation::Collections::IObservableVector<Windows::Foundation::IInspectable> m_rows{nullptr};
        std::unordered_map<uint64_t, SRUpscale::QueueRow> m_rowById;
        std::unordered_map<uint64_t, srup_app::PixelSize> m_sizeById; // displayed sizes read so far ({0,0}: unreadable)
        std::unordered_map<uint64_t, srup_app::TrueSizeMeasure> m_trueSizes; // the photos measured so far
        std::unordered_map<uint64_t, double> m_trueKeep;                     // the percent set by hand
        uint64_t m_measuring = 0;                 // by MeasureLater
        uint64_t m_unmeasured = 0;                // it could not be; tried again when it is shown anew
        std::unordered_set<uint64_t> m_measureTried; // by MeasureRun
        uint64_t m_current = 0;                   // the item shown in the viewer
        bool m_running = false;                   // a run is in progress (milestone 5); drops then append

        std::unique_ptr<Split> m_split; // from the start of a shared run until both have ended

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
        bool m_remoteFacesTold = false; // and without Small face fix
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
        size_t m_closeLoses = 0; // results made here that the user has agreed to lose in this closing (AgreedToLoseUnsaved)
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
        double m_resultReduction = 1;             // True size: the part of it that the saved picture has, too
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
        HCURSOR m_cursorZoom = nullptr, m_cursorOpen = nullptr, m_cursorClosed = nullptr, m_cursorCross = nullptr, m_cursorPick = nullptr;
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
