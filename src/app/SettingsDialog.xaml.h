#pragma once
#include "SettingsDialog.g.h"

#include "Gpus.h"
#include "ModelsHost.h"
#include "Vast.h"
#include "VideoOptions.h"

#include <atomic>
#include <map>
#include <memory>
#include <set>
#include <string>

namespace winrt::SRUpscale::implementation
{
    struct SettingsDialog : SettingsDialogT<SettingsDialog>
    {
        SettingsDialog();
        void InitializeComponent();
        // The main window's models and downloads; set before the dialog is shown, released when it closes.
        void SetHost(srup_app::ModelsHost* host);
        // Opens at Models with the download choice focused (the model drop-down's "Download models..."); with `wanted`, with
        // the list of adapters and colour models open at that group ("Download adapters...").
        void ShowDownloads(std::optional<srup_app::PageGroup> wanted = {});
        void ShowVideo(); // opened from the main window's Videos group
        void ShowRemote(); // opened for the vast.ai key
        // A run on a rented GPU is on as the dialog opens (none can begin while it is open): the key is kept.
        void SetRemoteRun(bool on);
        bool KeyChanged() const { return m_keyChanged; } // a key was saved while the dialog was open

        void OnSectionChanged(Microsoft::UI::Xaml::Controls::SelectorBar const&, Microsoft::UI::Xaml::Controls::SelectorBarSelectionChangedEventArgs const&);
        Windows::Foundation::IAsyncAction OnBrowseModelsFolder(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnResetModelsFolder(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        Windows::Foundation::IAsyncAction OnBrowseVaeFolder(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnAutoVaeFolder(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnRescan(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnDownloadChoiceChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnPageOpening(Windows::Foundation::IInspectable const&, Windows::Foundation::IInspectable const&);
        void OnPageAllClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnPageReloadClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnPageDownloadClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnDownloadClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnOutputLocationChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnSuffixChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::TextChangedEventArgs const&);
        Windows::Foundation::IAsyncAction OnBrowseOutputFolder(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnFormatChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnJpegQualityChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        Windows::Foundation::IAsyncAction OnBrowseTreeCopyFolder(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnTreeCopyBesideClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnVideoChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnAfterInterruptedChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnGreyToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnTilingChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnVaePrecisionChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnSendToToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnCrashLogToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnBucketsChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnDetailSliderChanged(Windows::Foundation::IInspectable const&,
                                   Microsoft::UI::Xaml::Controls::Primitives::RangeBaseValueChangedEventArgs const&);
        void OnEngineChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnFastVaeToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnLoadOnDemandToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnAskAgainClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnLookChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnLookListClosed(Windows::Foundation::IInspectable const&, Windows::Foundation::IInspectable const&);
        void OnShowFidelityToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnTilePipelineToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnOverlapChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::Primitives::RangeBaseValueChangedEventArgs const&);
        void OnOverlapBoxChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        void OnMaskEdgeChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        void OnMaskEdgeAuto(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnRecolorStrengthChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        void OnVersionsChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        void OnGpuClicked(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnRemoteKeyDown(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::KeyRoutedEventArgs const& e);
        void OnRemoteKeySave(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnRemoteKeyTest(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnRemoteKeyRemove(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnRemotePerHourChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        void OnRemotePerRunChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        Windows::Foundation::IAsyncAction OnBrowseRemoteIgnored(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnClearRemoteIgnored(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnRemoteRecordsOpen(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);

    private:
        void LoadFromSettings();
        void ListColors();
        void ShowMaskEdge();
        void ShowLook();
        bool m_lookWaits = false; // chosen, not shown yet
        std::vector<winrt::Microsoft::UI::Xaml::Media::SolidColorBrush> m_samples; // in the list of colors, one per Accent
        void ShowOverlap();
        void RefreshModels();
        void UpdateDownloadRows();
        void RefreshDownloadChoice();
        srup_app::DownloadFile const* ChosenDownload() const;
        void RefreshPage();
        void UpdatePageChoice();
        void OpenPageList();
        void UpdateOutputUi();
        void UpdateVideoUi();
        void BuildGpuList();
        void UpdateMinimumTiers();
        void LoadAbout();
        bool UpdateRemoteKeyUi(); // returns whether a rental is noted on this PC
        void ShowKeyResult(winrt::hstring const& text, winrt::hstring const& details = {});
        void StopKeyTest();
        winrt::fire_and_forget TestKeyAsync(std::string key, std::shared_ptr<std::atomic<bool>> stop);
        void UpdateRemoteIgnored();
        winrt::fire_and_forget CountIgnored(srup_app::VastLimits limits, int read);
        HWND OwnerWindow();
        srup_app::ModelsHost* m_host = nullptr;
        // The download choice: the catalogue's files not yet here and not under way, as listed (by catalogue key).
        std::vector<int> m_offered;
        // The list of adapters and colour models: a check box for each file of the project's page, under its group's
        // heading. The marks are kept by catalogue key, so that the list can be built again.
        std::vector<srup_app::DownloadFile const*> RowFiles(srup_app::DownloadFile const& f) const;
        std::optional<srup_app::PageGroup> m_wanted; // the group it is to open at
        bool m_selectionAsked = false;               // opened for the selection model: the list says so when the page has none
        Microsoft::UI::Dispatching::DispatcherQueueTimer m_openTimer{nullptr}; // while it waits to be shown
        std::wstring m_pageShown;                    // the files and their states, as listed
        std::set<int> m_pageMarks;
        std::map<int, Microsoft::UI::Xaml::Controls::CheckBox> m_pageBoxes; // of those that can be fetched
        std::set<int> m_pageEarlier; // of those, the earlier versions of an adapter for tones: not marked by Select all
        // One line per download under way: its state, a bar, Pause or Resume, Cancel.
        struct ProgressRow
        {
            Microsoft::UI::Xaml::Controls::Grid panel{nullptr};
            Microsoft::UI::Xaml::Controls::TextBlock status{nullptr};
            Microsoft::UI::Xaml::Controls::ProgressBar bar{nullptr};
            Microsoft::UI::Xaml::Controls::Button pause{nullptr}, cancel{nullptr};
        };
        std::map<int, ProgressRow> m_progressRows;
        std::vector<srup_app::VideoEncoder> m_videoEncoders;           // the encoder list's entries, Automatic first
        std::vector<srup_app::GpuInfo> m_gpus;                         // the CUDA devices, as the engine lists them
        std::vector<Microsoft::UI::Xaml::Controls::CheckBox> m_gpuBoxes; // one per entry of m_gpus
        std::shared_ptr<std::atomic<bool>> m_testStop; // of the key test under way; null: none
        bool m_remoteRun = false;                      // SetRemoteRun
        bool m_saveArmed = false;                      // Save has warned and reads "Save anyway"
        bool m_keyChanged = false;
        int m_ignoredRead = 0;                         // the latest reading of the ignored list: an earlier one says nothing
        bool m_loading = true; // true until the stored values are in the controls: XAML loading fires change events (a slider coerced to its minimum)
    };
}

namespace winrt::SRUpscale::factory_implementation
{
    struct SettingsDialog : SettingsDialogT<SettingsDialog, implementation::SettingsDialog>
    {
    };
}
