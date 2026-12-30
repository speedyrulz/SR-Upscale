#include "pch.h"
#include "MainWindow.xaml.h"
#if __has_include("MainWindow.g.cpp")
#include "MainWindow.g.cpp"
#endif

#include "AppContext.h"
#include "ImageInfo.h"
#include "RemoteHost.h"
#include "Looks.h"
#include "SettingsDialog.xaml.h"

#include <microsoft.ui.xaml.window.h>
#include <winrt/Windows.UI.ViewManagement.h>

#include <filesystem>
#include <limits>
#include <random>

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;
namespace fs = std::filesystem;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        // The Color model list's download row, in place of an id (which never has a "?").
        constexpr char kDownloadAdapters[] = "?adapters";

        // The colorizers (of the earlier methods, OldColor.h) in the application's words: the short name for a list row while the
        // file is not here, and one line on the look (the files' own lines tell of papers and weights).
        struct ColorizerText
        {
            std::string_view id;
            wchar_t const* name;
            wchar_t const* look;
        };
        constexpr ColorizerText kColorizerTexts[] = {
            {"ddcolor-artistic", L"ColorizerNameArtistic", L"ColorizerLookArtistic"},
            {"ddcolor-modelscope", L"ColorizerNameNatural", L"ColorizerLookNatural"},
            {"old-photos-1", L"ColorizerNameOldPhotos", L"ColorizerLookOldPhotos"},
        };
        ColorizerText const* FindColorizerText(std::string_view id)
        {
            for (auto const& t : kColorizerTexts)
                if (t.id == id) return &t;
            return nullptr;
        }
    }

    MainWindow::MainWindow()
    {
    }

    void MainWindow::InitializeComponent()
    {
        MainWindowT::InitializeComponent();
        SetupWindow();
        LoadOptionsToUi();
        ApplyTheme(Ctx().settings.theme);
        RefreshModelList();
        RestorePlacement();
        StartEngine();
        StartForwarding();
        WatchTouchTest();
        SetupTouchPanel();
    }

    void MainWindow::SetupWindow()
    {
        Title(RemoteBackend() == RemoteMode::Test ? Str(L"RemoteTestTitle") : Str(L"AppTitle"));
        auto native = this->try_as<::IWindowNative>();
        if (native) native->get_WindowHandle(&m_hwnd);
        Ctx().mainHwnd = m_hwnd;
        SetWindowIcon();
        SetTaskbarIdentity(true);
        m_appWindow = AppWindow();
        if (auto presenter = m_appWindow.Presenter().try_as<Microsoft::UI::Windowing::OverlappedPresenter>())
        {
            // Effective pixels; the presenter scales them with the monitor's DPI.
            presenter.PreferredMinimumWidth(kLeastWindow);
            presenter.PreferredMinimumHeight(600);
        }
        m_closingToken = m_appWindow.Closing([this](auto const&, Microsoft::UI::Windowing::AppWindowClosingEventArgs const& args) {
            EndEdits();
            RememberPlacement();
            Ctx().Save();
            if (!LetClose()) args.Cancel(true);
        });
        RootGrid().ActualThemeChanged([this](auto const&, auto const&) { ColorTitleBar(); }); // with "System", Windows changes it
        EmptyHint().Text(Str(L"EmptyHintText"));
        m_extensions = DecodableExtensions();
        m_rows = single_threaded_observable_vector<IInspectable>();
        QueueList().ItemsSource(m_rows);
        RootGrid().Loaded([this](auto const&, auto const&) { InstallLegacyMouseHook(); });
        RootGrid().AddHandler(UIElement::PointerWheelChangedEvent(),
                              box_value(Input::PointerEventHandler([this](IInspectable const&, Input::PointerRoutedEventArgs const&) {
                                  if (QueueMenu().IsOpen()) QueueMenu().Hide(); // a wheel turn closes the queue menu and scrolls
                              })),
                              true);
        // Pointer input over the list goes through the menu's light-dismiss layer, so with the menu open a wheel turn
        // scrolls the list and a click on a row selects it (both also close the menu).
        QueueMenu().OverlayInputPassThroughElement(QueueList());
        QueueMenu().Opened([this](auto const&, auto const&) { OnQueueMenuOpened(); });
        QueueMenu().Closed([this](auto const&, auto const&) { OnQueueMenuClosed(); });
        QueueList().AddHandler(UIElement::PointerMovedEvent(),
                               box_value(Input::PointerEventHandler(this, &MainWindow::OnQueuePointerMoved)), true);
        QueueList().AddHandler(UIElement::PointerReleasedEvent(),
                               box_value(Input::PointerEventHandler(this, &MainWindow::OnQueuePointerReleased)), true);
        QueueList().AddHandler(UIElement::ContextRequestedEvent(),
                               box_value(Windows::Foundation::TypedEventHandler<UIElement, Input::ContextRequestedEventArgs>(
                                   [this](UIElement const& s, Input::ContextRequestedEventArgs const& e) { OnQueueContextRequested(s, e); })),
                               true);
        SetupViewer();
        ModelBanner().IsOpen(false);
        MessageBar().IsOpen(false);
        RunStatusText().Text(L"");
        ViewerSizeText().Text(L"");

        CreativityValueBox().NumberFormatter(MakeValueFormatter(0));
        SeedRow().Visibility(EngineStochastic() ? Visibility::Visible : Visibility::Collapsed);
        for (NumberBox const& box : {FidelityValueBox(), SharpenValueBox(), KeepTintValueBox(), ContrastValueBox(), GrainValueBox(), ToneHighlightsValueBox(), ToneShadowsValueBox()})
            box.NumberFormatter(MakeValueFormatter(2));

        for (Primitives::Thumb const& splitter : {PaneSplitter(), TouchSplitter()})
        {
            // A divider shows the left-right resize cursor. ProtectedCursor is reachable through the element's protected
            // interface; without it the divider still works with the ordinary arrow.
            if (auto prot = splitter.try_as<IUIElementProtected>())
                prot.ProtectedCursor(Microsoft::UI::Input::InputSystemCursor::Create(Microsoft::UI::Input::InputSystemCursorShape::SizeWestEast));
            // The Thumb marks pointer presses as handled, so the divider's own handlers listen for handled events too.
            splitter.AddHandler(UIElement::PointerPressedEvent(), box_value(Input::PointerEventHandler{this, &MainWindow::OnSplitterPressed}), true);
            splitter.AddHandler(UIElement::PointerMovedEvent(), box_value(Input::PointerEventHandler{this, &MainWindow::OnSplitterMoved}), true);
            splitter.AddHandler(UIElement::PointerReleasedEvent(), box_value(Input::PointerEventHandler{this, &MainWindow::OnSplitterReleased}), true);
            splitter.AddHandler(UIElement::PointerCaptureLostEvent(), box_value(Input::PointerEventHandler{this, &MainWindow::OnSplitterCaptureLost}), true);
        }
        OptionsPane().Loaded([weak = get_weak()](auto const&, auto const&) {
            if (auto self = weak.get()) self->ComputePaneMinimum();
        });
    }

    // ---- window placement --------------------------------------------------------------------------------------

    void MainWindow::RestorePlacement()
    {
        auto const& w = Ctx().settings.window;
        if (!m_hwnd) return;
        if (w.valid)
        {
            // Only restore a rectangle that still overlaps a monitor (a monitor may have been removed).
            RECT r{w.x, w.y, w.x + w.width, w.y + w.height};
            if (MonitorFromRect(&r, MONITOR_DEFAULTTONULL) != nullptr)
            {
                WINDOWPLACEMENT wp{sizeof(wp)};
                GetWindowPlacement(m_hwnd, &wp);
                wp.rcNormalPosition = r;
                wp.showCmd = w.maximized ? SW_SHOWMAXIMIZED : SW_SHOWNORMAL;
                wp.flags = 0;
                SetWindowPlacement(m_hwnd, &wp);
                return;
            }
        }
        // First start: 1280 x 820 effective pixels, centred on the primary monitor's work area.
        UINT dpi = GetDpiForWindow(m_hwnd);
        int32_t width = MulDiv(1280, static_cast<int>(dpi), 96), height = MulDiv(820, static_cast<int>(dpi), 96);
        auto area = Microsoft::UI::Windowing::DisplayArea::Primary().WorkArea();
        width = std::min(width, area.Width);
        height = std::min(height, area.Height);
        m_appWindow.MoveAndResize({area.X + (area.Width - width) / 2, area.Y + (area.Height - height) / 2, width, height});
    }

    void MainWindow::RememberPlacement()
    {
        if (!m_hwnd) return;
        WINDOWPLACEMENT wp{sizeof(wp)};
        if (!GetWindowPlacement(m_hwnd, &wp)) return;
        auto& w = Ctx().settings.window;
        w.valid = true;
        w.x = wp.rcNormalPosition.left;
        w.y = wp.rcNormalPosition.top;
        w.width = wp.rcNormalPosition.right - wp.rcNormalPosition.left;
        w.height = wp.rcNormalPosition.bottom - wp.rcNormalPosition.top;
        w.maximized = wp.showCmd == SW_SHOWMAXIMIZED || IsZoomed(m_hwnd) ||
                      (wp.showCmd == SW_SHOWMINIMIZED && (wp.flags & WPF_RESTORETOMAXIMIZED)); // closed from the taskbar
    }

    // ---- theme -------------------------------------------------------------------------------------------------

    void MainWindow::ApplyTheme(Theme theme)
    {
        ElementTheme et = theme == Theme::Dark ? ElementTheme::Dark : theme == Theme::Light ? ElementTheme::Light : ElementTheme::Default;
        RootGrid().RequestedTheme(et);
        ColorTitleBar(); // first: it may put the title bar back as it was
        using Microsoft::UI::Windowing::TitleBarTheme;
        m_appWindow.TitleBar().PreferredTheme(theme == Theme::Dark    ? TitleBarTheme::Dark
                                              : theme == Theme::Light ? TitleBarTheme::Light
                                                                      : TitleBarTheme::UseDefaultAppMode);
        ThemeSystemButton().IsChecked(theme == Theme::System);
        ThemeDarkButton().IsChecked(theme == Theme::Dark);
        ThemeLightButton().IsChecked(theme == Theme::Light);
    }

    // Another look or color was chosen in Settings > Theme, over this window.
    bool MainWindow::LookChanged()
    {
        if (!PutLook(Ctx().settings.look, Ctx().settings.accent, true)) return false;
        srup_app::Refresh(RootGrid());
        ApplyTheme(Ctx().settings.theme); // the title bar
        return true;
    }

    void MainWindow::ColorTitleBar()
    {
        auto const bar = m_appWindow.TitleBar();
        auto const color = TitleBarColor(Ctx().settings.look, RootGrid().ActualTheme() == ElementTheme::Dark);
        if (!color) // Windows draws it as it likes. "No color" is not that: it would be black or white.
        {
            if (std::exchange(m_titleBarColored, false)) bar.ResetToDefault();
            return;
        }
        m_titleBarColored = true;
        bar.BackgroundColor(color);
        bar.InactiveBackgroundColor(color);
        bar.ButtonBackgroundColor(color);
        bar.ButtonInactiveBackgroundColor(color);
    }

    void MainWindow::OnThemeClick(IInspectable const& sender, RoutedEventArgs const&)
    {
        auto tag = unbox_value<hstring>(sender.as<FrameworkElement>().Tag());
        Theme t = tag == L"1" ? Theme::Dark : tag == L"2" ? Theme::Light : Theme::System;
        Ctx().settings.theme = t;
        ApplyTheme(t);
        Ctx().Save();
    }

    // ---- options pane ------------------------------------------------------------------------------------------

    void MainWindow::LoadOptionsToUi()
    {
        m_loading = true;
        ShowAdvanced();
        auto const& s = Ctx().settings;
        auto const& o = s.options;
        SeedBox().Value(static_cast<double>(o.seed));
        SharpenMethodCombo().SelectedIndex(static_cast<int32_t>(o.sharpenMethod));
        ColorFixCombo().SelectedIndex(static_cast<int32_t>(o.colorFix));
        // Restore colors: the drop-down lists Auto, Always, Never.
        ColorRestoreCombo().SelectedIndex(o.colorRestore == ColorRestoreMode::Auto ? 0 : o.colorRestore == ColorRestoreMode::Always ? 1 : 2);
        ColorInputCombo().SelectedIndex(static_cast<int32_t>(o.colorInput));
        SkinTonesCombo().SelectedIndex(static_cast<int32_t>(o.skinTones));
        UpdateSmallFacesUi();
        ResizeModeCombo().SelectedIndex(static_cast<int32_t>(o.resize.mode));
        ResizeWidthBox().Value(o.resize.width);
        ResizeHeightBox().Value(o.resize.height);
        ResizeFitCombo().SelectedIndex(static_cast<int32_t>(o.resize.fit));
        ResizeConditionCombo().SelectedIndex(static_cast<int32_t>(o.resize.condition));
        ResizeExpander().IsExpanded(s.resizeExpanded);
        VideosGroup().IsExpanded(s.videosOpen);
        StillsGroup().IsExpanded(s.stillsOpen);
        VideoQualityCombo().SelectedIndex(static_cast<int32_t>(s.video.quality));
        ParallelBox().Value(s.filesInParallel);
        ResizeBackSwitch().IsOn(o.resizeBack);
        RedEyeSwitch().IsOn(o.redEye);
        SaveAutoSwitch().IsOn(s.saveAutomatically);
        UpscaleOnCombo().SelectedIndex(static_cast<int32_t>(s.remote.upscaleOn));
        FileFormatCombo().SelectedIndex(static_cast<int32_t>(s.outputFormat));
        SizeStatusLine();
        m_loading = false;
        UpdateScaleButtons();
        SyncValueControls();
        UpdateResizeUi();
        UpdateColorUi();
        UpdateVideoUi(); // the Videos group shows its size, quality and encoding with the queue still empty
    }

    // ---- Restore colors ----------------------------------------------------------------------------------------

    // What the Color model list and Recover tones have to offer, once the engine is there: the signals of res\signals\ and the
    // styles of res\styles\, listed from their files' headers. And the small model of res\color\ that tells Auto whether a photo is
    // faded, loaded on the CPU (a millisecond or two).
    void MainWindow::LoadColorModels()
    {
        auto models = std::make_shared<ColorModels>();
        models->Load(Ctx().engine, Ctx().exeDir + L"color\\", !kOldColor);
        m_colorModels = models;
        auto colorizers = std::make_shared<Colorizers>();
        m_colorizers = colorizers;
        auto adapters = std::make_shared<Adapters>();
        adapters->Scan(Ctx().engine, SignalFolder() + L"\\", Adapters::Folder::Signals);
        adapters->Scan(Ctx().engine, StyleFolder() + L"\\", Adapters::Folder::Styles);
        m_adapters = adapters;
        if constexpr (kOldColor)
        {
            // The colorizers of res\colorize\, listed from their files; each loads on the card at its first use, and is
            // freed whenever the upscaler's cards are released (before the upscaler loads, on Eject, on closing).
            colorizers->Scan(Ctx().engine, ColorizeFolder() + L"\\");
            // The colour adapters of res\adapters\: the upscaler runs them (MainWindow.Color.cpp).
            adapters->Scan(Ctx().engine, AdapterFolder() + L"\\", Adapters::Folder::Earlier);
        }
        LoadSkinFinder();
        m_objects = std::make_shared<ObjectFinder>(Ctx().engine);
        if (m_engine)
            m_engine->SetReleaseGuard([colorizers, finder = m_skinFinder, objects = m_objects, soft = m_softCard](std::function<void(std::vector<int32_t> const&)> const& release) {
                auto const both = [&](std::vector<int32_t> const& used) {
                    soft->ReleaseAround([&](std::vector<int32_t> const& also) {
                        std::vector<int32_t> all = used;
                        for (int32_t const d : also)
                            if (std::find(all.begin(), all.end(), d) == all.end()) all.push_back(d);
                        release(all);
                    });
                };
                colorizers->ReleaseAround([&] { finder->ReleaseAround([&] { objects->ReleaseAround(both); }); });
            });
        SyncFill();
        RenewColorChoice();
        UpdateColorUi();
    }

    // A signal or a style that is not here any more, but another version of it is: that one.
    // A choice of an earlier version, none or one of its methods: the first choice of a new installation instead. With it Always becomes Auto,
    // this once: a small model hardly changed a good colour photo, a signal repaints it.
    void MainWindow::RenewColorChoice()
    {
        SettleSteps();
        SettleHidden();
        struct Renewed // nobody chose it: no step
        {
            MainWindow& w;
            ~Renewed() { w.RenewSteps(); }
        } const renewed{*this};
        auto& o = Ctx().settings.options;
        o.colorModel = InstalledVersion(m_adapters->Entries(), o.colorModel);
        if (kOldColor || IsSignalOrStyle(o.colorModel)) return;
        o.colorModel = FirstColorChoice(ColorChoices(m_adapters->Entries()));
        if (o.colorRestore != ColorRestoreMode::Always) return;
        o.colorRestore = ColorRestoreMode::Auto;
        bool const was = std::exchange(m_loading, true);
        ColorRestoreCombo().SelectedIndex(0);
        m_loading = was;
    }

    // The group's controls: the model list, the note under it on the selected entry, Contrast (and Keep tone, of the earlier
    // methods) where the entry has it.
    void MainWindow::UpdateColorUi()
    {
        bool const was = m_loading;
        m_loading = true;
        auto const& o = Ctx().settings.options;
        // A signal or a style is made for one model: shown, but off, while another is chosen or there is no graphics card. The
        // note under the list says why.
        ModelFile const* const upscaler = SelectedModel();
        int32_t const model = upscaler ? upscaler->info.variant : SRUP_VARIANT_4B;
        bool const flash = model != SRUP_VARIANT_4B, gpu = ColorizeDevice() >= 0;
        if (m_adapters) m_adapters->UseModel(model);
        ColorKind const kind = SelectedColorKind();
        struct Row
        {
            hstring text;
            std::string id;
            bool enabled;
            bool grouped = false;
            hstring tip{};
        };
        std::vector<Row> rows;
        // Set by a restored result or an earlier session, but not here: shown as what it is, never replaced. Its row
        // stays when another entry is chosen (no rebuild from the list's own SelectionChanged, see below).
        if (kind == ColorKind::Missing) m_missingColor = o.colorModel;
        bool const missing = !m_missingColor.empty() && ColorKindOf(m_missingColor) == ColorKind::Missing;
        hstring lostRow;
        if (missing)
        {
            ColorizerText const* const text = FindColorizerText(m_missingColor);
            lostRow = StrF(L"ColorModelMissing", {text ? std::wstring(Str(text->name)) : MissingColorName(m_missingColor)});
        }
        // The colour signals first, without a heading; then the styles under theirs, which cannot be chosen.
        std::vector<ColorChoice> const choices = m_adapters ? ColorChoices(m_adapters->Entries()) : std::vector<ColorChoice>();
        for (bool const style : {false, true})
        {
            bool heading = style;
            for (auto const& c : choices)
            {
                if (c.style != style) continue;
                if (std::exchange(heading, false)) rows.push_back({Str(L"GroupStyles"), std::string(), false});
                rows.push_back({to_hstring(c.name), c.id, gpu && c.RunsOn(model), false, to_hstring(c.description)});
            }
            if (missing && (style ? !m_missingColor.starts_with("signal-") : m_missingColor.starts_with("signal-"))) rows.push_back({lostRow, m_missingColor, false});
        }
        if (m_adapters && choices.empty()) rows.push_back({Str(L"ColorDownloadKandinsky"), kDownloadAdapters, gpu});
        if constexpr (kOldColor)
        {
            // The earlier methods below them, by what they do, for that decides which pictures Auto changes: what restores faded
            // colours, then what colorizes. Each in two groups, the upscaler with an adapter and the small models that are
            // fast, under a heading that says why when its entries are off.
            hstring above; // the last heading: without a graphics card what colorizes has one for both groups
            auto const addGroup = [&](hstring const& heading, std::vector<Row> const& entries) {
                if (entries.empty()) return;
                if (heading != above) rows.push_back({heading, std::string(), false});
                above = heading;
                rows.insert(rows.end(), entries.begin(), entries.end());
            };
            std::vector<Row> restorers, restorersFast, colorizing, colorizingFast;
            if (m_colorModels)
                for (auto const& e : m_colorModels->Entries()) restorersFast.push_back({to_hstring(e.name), e.id, true, true});
            if (m_adapters)
                for (auto const& e : m_adapters->Entries())
                {
                    hstring const name = to_hstring(e.info.name);
                    bool const runs = gpu && !flash;
                    if (e.info.kind == SRUP_ADAPTER_RESTORE)
                        restorers.push_back({name, e.info.id, runs, true, StrF(L"RestorerTip", {std::wstring(to_hstring(e.info.description))})});
                    else if (e.info.kind == SRUP_ADAPTER_COLORIZE) colorizing.push_back({name, e.info.id, runs, true});
                    else if (e.info.kind == SRUP_ADAPTER_GUIDED) colorizing.push_back({name, e.info.id, runs, true, Str(L"GuidedTip")});
                }
            if (m_colorizers)
                for (auto const& e : m_colorizers->Entries())
                {
                    ColorizerText const* const text = FindColorizerText(e.id);
                    colorizingFast.push_back({to_hstring(e.name), e.id, gpu, true, StrF(L"ColorizerTip", {std::wstring(text ? Str(text->look) : to_hstring(e.description))})});
                }
            addGroup(Str(!gpu ? L"GroupRestoreNoGpu" : flash ? L"GroupRestoreNot4B" : L"GroupRestore"), restorers);
            addGroup(Str(L"GroupRestoreFast"), restorersFast);
            addGroup(Str(!gpu ? L"GroupColorizeNoGpu" : flash ? L"GroupColorizeNot4B" : L"GroupColorize"), colorizing);
            addGroup(Str(gpu ? L"GroupColorizeFast" : L"GroupColorizeNoGpu"), colorizingFast);
        }
        // Rebuilt only when the entries change: this runs from the list's own SelectionChanged, and taking the
        // ComboBoxItem being selected out of the list there brings XAML down (0xc000027b).
        std::wstring key;
        for (auto const& r : rows) key += std::wstring(r.text) + (r.enabled ? L"|1|" : L"|0|");
        if (key != m_colorListKey)
        {
            m_colorListKey = key;
            ColorModelCombo().Items().Clear();
            m_colorModelIds.clear();
            for (auto const& r : rows)
            {
                ComboBoxItem item;
                item.Content(box_value(r.text));
                item.IsEnabled(r.enabled);
                if (r.grouped) item.Padding({23, 5, 11, 7}); // 12 more than its own, in the open list only
                if (!r.tip.empty()) ToolTipService::SetToolTip(item, box_value(r.tip));
                ColorModelCombo().Items().Append(item);
                m_colorModelIds.push_back(r.id);
            }
        }
        std::string const chosen = kind == ColorKind::Model ? m_colorModels->Find(o.colorModel)->id : kind == ColorKind::None ? std::string() : o.colorModel;
        int32_t selected = -1;
        for (size_t i = 0; i < m_colorModelIds.size(); ++i)
            if (!chosen.empty() && m_colorModelIds[i] == chosen) selected = int32_t(i);
        if (ColorModelCombo().SelectedIndex() != selected) ColorModelCombo().SelectedIndex(selected);
        bool const on = o.colorRestore != ColorRestoreMode::Never;
        ColorModelCombo().IsEnabled(on && std::any_of(rows.begin(), rows.end(), [&](Row const& r) { return !r.id.empty() && r.id != chosen; }));
        KeepTintSlider().IsEnabled(on);
        KeepTintValueBox().IsEnabled(on);
        // Colours painted anew keep nothing of the photo's own, but a contrast is proposed with them; not by a style that never
        // sees a photo's colours.
        Adapters::Entry const* const adapter = m_adapters ? m_adapters->Find(o.colorModel) : nullptr;
        bool const paints = !kOldColor || kind == ColorKind::Painter || (kind == ColorKind::Adapter && adapter->info.kind == SRUP_ADAPTER_GUIDED);
        bool const greyOnly = kind == ColorKind::Painter && adapter->GreyOnly();
        KeepTintRow().Visibility(paints ? Visibility::Collapsed : Visibility::Visible);
        ContrastRow().Visibility(paints && !greyOnly ? Visibility::Visible : Visibility::Collapsed);
        ContrastSlider().IsEnabled(on);
        ContrastValueBox().IsEnabled(on);
        // Film grain: what a photo drawn anew in black and white keeps of its own.
        GrainRow().Visibility(kind == ColorKind::Painter && MakesBlackAndWhite(adapter->info) ? Visibility::Visible : Visibility::Collapsed);
        GrainSlider().IsEnabled(on);
        GrainValueBox().IsEnabled(on);
        // Treat as: what a signal or a style is shown; no choice for a style that never sees a photo's colours.
        ColorInputRow().Visibility(kind == ColorKind::Painter && !greyOnly ? Visibility::Visible : Visibility::Collapsed);
        ColorInputCombo().IsEnabled(on);
        UpdateTreatAs();
        // The line below is for what is the matter alone: why the entry is off, or that its file is missing. What the entry is, its tooltip says.
        std::wstring note, tip;
        auto const add = [](std::wstring& to, hstring const& text) {
            if (!to.empty() && !text.empty()) to += L" ";
            to += text;
        };
        if (kind == ColorKind::Painter)
        {
            add(tip, to_hstring(adapter->info.description));
            if (greyOnly) add(tip, Str(L"StyleNoteGrey"));
            if (on && !gpu) add(note, Str(L"ToneNoteNoGpu"));
            else if (on && adapter->info.variant != model) add(note, Str(L"AdapterNoteFlash"));
        }
        else if (kind == ColorKind::Adapter)
        {
            add(tip, to_hstring(adapter->info.description));
            if (on && flash) add(note, Str(L"AdapterNoteFlash"));
        }
        else if (on && kind == ColorKind::Restorer && flash) add(note, Str(L"RestorerNoteFlash"));
        else if (kind == ColorKind::Colorizer)
        {
            ColorizerText const* const text = FindColorizerText(o.colorModel);
            add(tip, text ? Str(text->look) : to_hstring(m_colorizers->Find(o.colorModel)->description));
        }
        else if (on && kind == ColorKind::Missing) add(note, StrF(L"ColorModelMissingNote", {MissingColorName(o.colorModel)}));
        ColorModelNote().Text(note);
        ColorModelNote().Visibility(note.empty() ? Visibility::Collapsed : Visibility::Visible);
        if (tip != m_colorModelTip) // (without one that of the row shows)
        {
            m_colorModelTip = tip;
            ToolTipService::SetToolTip(ColorModelCombo(), tip.empty() ? nullptr : box_value(hstring(tip)));
        }
        m_loading = was;
        UpdateToneUi();
    }

    // Recover tones: the switch is off and disabled without its adapter (with a link to the download), and disabled with
    // the reason where the adapter cannot run; the setting is kept through both. The sliders show while it is in use.
    void MainWindow::UpdateToneUi()
    {
        bool const was = m_loading;
        m_loading = true;
        auto const& o = Ctx().settings.options;
        bool const known = m_adapters != nullptr; // before that the switch shows the setting
        bool const installed = !known || InstalledTone();
        bool const runs = !known || AdaptersRun() || (m_scanPending && ColorizeDevice() >= 0);
        ToneSwitch().IsEnabled(installed && runs);
        ToneSwitch().IsOn(installed && o.tone);
        Visibility const sliders = installed && runs && o.tone ? Visibility::Visible : Visibility::Collapsed;
        ToneHighlightsRow().Visibility(sliders);
        ToneShadowsRow().Visibility(sliders);
        hstring note;
        if (installed && !runs) note = Str(ColorizeDevice() < 0 ? L"ToneNoteNoGpu" : L"AdapterNote");
        if (ToneNote().Text() != note) ToneNote().Text(note);
        ToneNote().Visibility(note.empty() ? Visibility::Collapsed : Visibility::Visible);
        // The link: without an adapter, and when the page (read when its list was opened) has a later version.
        DownloadFile const* const later = known && installed ? LaterTone() : nullptr;
        ToneDownloadLink().Content(box_value(later ? StrF(L"ToneDownloadLater", {to_hstring(later->id)}) : Str(L"ColorDownloadKandinsky")));
        ToneDownloadLink().Visibility(!installed || later ? Visibility::Visible : Visibility::Collapsed);
        Adapters::Entry const* const tone = InstalledTone();
        hstring const tip = tone ? StrF(L"ToneTipAdapter", {Str(L"ToneTip"), to_hstring(tone->info.id)}) : Str(L"ToneTip");
        ToolTipService::SetToolTip(ToneRow(), box_value(tip));
        Automation::AutomationProperties::SetHelpText(ToneSwitch(), tip);
        m_loading = was;
        UpdateSmallFacesUi(); // these two depend on the same things
        UpdateTouchUi();
    }

    void MainWindow::OnToneToggled(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        Ctx().settings.options.tone = ToneSwitch().IsOn();
        UpdateToneUi();
        OnToneChanged();
    }

    // Switched, or another version of the adapter is in use. The tones come before the upscale: other tiles. So does what a guided
    // colorizer takes away.
    void MainWindow::OnToneChanged()
    {
        DropStaleJobs();
        OnColorStepsChanged();
        OnJobOptionsChanged();
    }

    void MainWindow::OnToneDownloadClick(IInspectable const&, RoutedEventArgs const&) { OpenSettings(true, false, PageGroup::Tones); }

    // Steps that are no longer wanted stop, their adapter leaves the card, and what the shown file lacks now is asked for,
    // also after a Cancel or a failure.
    void MainWindow::OnColorStepsChanged()
    {
        StopColoring([this](ColorRun const& c) { return c.waiters.empty() && !StepWanted(c); });
        std::vector<std::wstring> wanted;
        UpscaleOptions const now = InEffect();
        if (now.colorRestore != ColorRestoreMode::Never)
            for (Adapters::Entry const* a : {SelectedAdapter(), SelectedRestorer(), PainterIn(now)})
                if (a) wanted.push_back(a->path);
        if (Adapters::Entry const* const kept = m_running && m_runItem ? AdapterFor(m_runItem) : nullptr) wanted.push_back(kept->path); // of the file under way
        if (Adapters::Entry const* const tone = ToneAdapter(now)) wanted.push_back(tone->path);
        if (Adapters::Entry const* const strokes = Ctx().settings.advanced ? StrokeSignal() : nullptr) wanted.push_back(strokes->path); // at every stroke
        if (m_engine) m_engine->KeepAdapters(std::move(wanted));
        if (auto w = m_work.find(m_current); w != m_work.end())
        {
            w->second.colorDeclined.clear();
            w->second.passDeclined.clear();
            w->second.healFailed = false;
            w->second.overlayAsked.clear();
            w->second.overlayPending = false;
        }
        UpdateModelStatus();
        UpdateRunEstimate();
        EnsureColorEstimate(m_current); // the shown file's estimate or pass, when it has none yet
        OnPostOptionsChanged(true);
    }

    // Puts the current option values into both the sliders and the value boxes beside them, without re-entering the handlers.
    void MainWindow::SyncValueControls()
    {
        bool const was = m_loading;
        m_loading = true;
        auto const& o = Ctx().settings.options;
        // Auto (training buckets): the mode's own Creativity, and Sharpen off (shown as 0, greyed out). Not with Advanced off, when it is hidden.
        bool const automatic = InEffect().resize.mode == ResizeMode::Auto;
        int32_t const creativity = automatic ? o.buckets.creativity : o.creativity;
        CreativitySlider().Value(creativity);
        CreativityValueBox().Value(creativity);
        UpdatePassesUi();
        FidelityRow().Visibility(Ctx().settings.showFidelity ? Visibility::Visible : Visibility::Collapsed); // Settings > Advanced
        FidelitySlider().Value(o.fidelity);
        FidelityValueBox().Value(o.fidelity);
        SharpenSlider().Value(automatic ? 0.0 : o.sharpen);
        SharpenValueBox().Value(automatic ? 0.0 : o.sharpen);
        SharpenSlider().IsEnabled(!automatic);
        SharpenValueBox().IsEnabled(!automatic);
        SharpenMethodCombo().IsEnabled(!automatic);
        SharpenAutoNote().Visibility(automatic ? Visibility::Visible : Visibility::Collapsed);
        KeepTintSlider().Value(o.keepTint);
        KeepTintValueBox().Value(o.keepTint);
        ContrastSlider().Value(o.contrast);
        ContrastValueBox().Value(o.contrast);
        GrainSlider().Value(o.filmGrain);
        GrainValueBox().Value(o.filmGrain);
        ToneHighlightsSlider().Value(o.toneHighlights);
        ToneHighlightsValueBox().Value(o.toneHighlights);
        ToneShadowsSlider().Value(o.toneShadows);
        ToneShadowsValueBox().Value(o.toneShadows);
        m_loading = was;
    }

    // The scale buttons: the selected one, and those the model can do. Auto (training buckets) sets the scale of each
    // picture itself: the buttons are greyed out with a note. 16x stands apart: 4x twice, for the pictures open now only.
    void MainWindow::UpdateScaleButtons()
    {
        auto const& o = Ctx().settings.options;
        bool const automatic = InEffect().resize.mode == ResizeMode::Auto;
        int32_t const sc = o.twice ? 0 : o.scale;
        ModelFile const* m = SelectedModel();
        Scale1Button().IsChecked(!automatic && sc == 1);
        Scale2Button().IsChecked(!automatic && sc == 2);
        Scale4Button().IsChecked(!automatic && sc == 4);
        Scale1Button().IsEnabled(!automatic && (!m || SupportsScale(m->info, 1)));
        Scale2Button().IsEnabled(!automatic && (!m || SupportsScale(m->info, 2)));
        Scale4Button().IsEnabled(!automatic && (!m || SupportsScale(m->info, 4)));
        Scale16Button().IsChecked(!automatic && o.twice);
        Scale16Button().IsEnabled(Scale4Button().IsEnabled());
        ScaleAutoNote().Visibility(automatic ? Visibility::Visible : Visibility::Collapsed);
        UpdatePassesUi();
        UpdatePaneSummaries();
    }

    // Passes: one in Auto (training buckets), and with 16x, which has two of its own; the choice is there again after them.
    void MainWindow::UpdatePassesUi()
    {
        bool const was = std::exchange(m_loading, true);
        auto const& o = Ctx().settings.options;
        bool const own = o.twice || o.resize.mode == ResizeMode::Auto;
        int32_t const passes = EarlierPasses(o) + 1;
        PassesSlider().Value(passes);
        PassesValueBox().Value(passes);
        PassesSlider().IsEnabled(!own);
        PassesValueBox().IsEnabled(!own);
        PassesResizeSwitch().IsOn(o.passesResize);
        PassesResizeSwitch().IsEnabled(passes > 1);
        PassesNote().Visibility(passes > 1 ? Visibility::Visible : Visibility::Collapsed);
        m_loading = was;
    }

    // Another size of the result, and other tiles.
    void MainWindow::OnPassesChanged()
    {
        UpdatePassesUi();
        UpdatePaneSummaries();
        UpdateResizeUi();
        OnJobOptionsChanged();
    }

    void MainWindow::OnPassesResizeToggled(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        Ctx().settings.options.passesResize = PassesResizeSwitch().IsOn();
        OnPassesChanged();
    }

    void MainWindow::OnScaleClick(IInspectable const& sender, RoutedEventArgs const&)
    {
        auto tag = unbox_value<hstring>(sender.as<FrameworkElement>().Tag());
        auto& o = Ctx().settings.options;
        o.twice = tag == L"16" && !o.twice; // a second click: back to the scale before
        if (tag != L"16") o.scale = tag == L"1" ? 1 : tag == L"4" ? 4 : 2;
        m_scaleNote.clear();
        UpdateScaleButtons();
        UpdateResizeUi();
        UpdateModelStatus();
        OnJobOptionsChanged();
    }

    void MainWindow::OnSliderChanged(IInspectable const& sender, Primitives::RangeBaseValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        auto& o = Ctx().settings.options;
        auto slider = sender.as<Slider>();
        double v = e.NewValue();
        if (slider == PassesSlider())
        {
            o.passes = std::clamp(static_cast<int32_t>(std::lround(v)), 1, kMaxPasses);
            return OnPassesChanged();
        }
        if (slider == CreativitySlider())
            (InEffect().resize.mode == ResizeMode::Auto ? o.buckets.creativity : o.creativity) = std::clamp(static_cast<int32_t>(std::lround(v)), 0, 8);
        else if (slider == FidelitySlider()) o.fidelity = SnapToStep(v, 0, 1, 0.05);
        else if (slider == SharpenSlider() && o.resize.mode != ResizeMode::Auto) o.sharpen = SnapToStep(v, 0, 2, 0.05);
        else if (slider == KeepTintSlider()) o.keepTint = SnapToStep(v, 0, 1, 0.05);
        else if (slider == ContrastSlider()) o.contrast = SnapToStep(v, 0, 1, 0.05);
        else if (slider == GrainSlider()) o.filmGrain = SnapToStep(v, 0, 1, 0.05);
        else if (slider == ToneHighlightsSlider()) o.toneHighlights = SnapToStep(v, 0, 1.5, 0.05);
        else if (slider == ToneShadowsSlider()) o.toneShadows = SnapToStep(v, 0, 1.5, 0.05);
        SyncValueControls();
        if (slider == CreativitySlider()) OnJobOptionsChanged();
        else if (slider == ToneHighlightsSlider() || slider == ToneShadowsSlider()) OnToneStrengthChanged();
        else
        {
            OnPostOptionsChanged();
            if (slider != KeepTintSlider()) AdjustMoves(slider == ContrastSlider() ? Adjusted::Contrast : slider == SharpenSlider() ? Adjusted::Sharpen : slider == GrainSlider() ? Adjusted::Grain : Adjusted::Fidelity);
        }
    }

    // A value typed into the box beside a slider. The box itself clamps to its range; the value is then snapped to the
    // slider's step. Text that is not a number (or an empty box) puts the previous value back.
    void MainWindow::OnValueBoxChanged(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        auto& o = Ctx().settings.options;
        double const v = e.NewValue();
        if (box == PassesValueBox())
        {
            // Posted, as below.
            DispatcherQueue().TryEnqueue([weak = get_weak()] {
                if (auto self = weak.get()) self->UpdatePassesUi();
            });
            int32_t const passes = std::isfinite(v) ? std::clamp(static_cast<int32_t>(std::lround(v)), 1, kMaxPasses) : o.passes;
            if (std::exchange(o.passes, passes) != passes) OnPassesChanged();
            return;
        }
        if (std::isfinite(v))
        {
            if (box == CreativityValueBox())
                (InEffect().resize.mode == ResizeMode::Auto ? o.buckets.creativity : o.creativity) = std::clamp(static_cast<int32_t>(std::lround(v)), 0, 8);
            else if (box == FidelityValueBox()) o.fidelity = SnapToStep(v, 0, 1, 0.05);
            else if (box == SharpenValueBox() && o.resize.mode != ResizeMode::Auto) o.sharpen = SnapToStep(v, 0, 2, 0.05);
            else if (box == KeepTintValueBox()) o.keepTint = SnapToStep(v, 0, 1, 0.05);
            else if (box == ContrastValueBox()) o.contrast = SnapToStep(v, 0, 1, 0.05);
            else if (box == GrainValueBox()) o.filmGrain = SnapToStep(v, 0, 1, 0.05);
            else if (box == ToneHighlightsValueBox()) o.toneHighlights = SnapToStep(v, 0, 1.5, 0.05);
            else if (box == ToneShadowsValueBox()) o.toneShadows = SnapToStep(v, 0, 1.5, 0.05);
        }
        // Posted, so the box finishes its own update before it is given the corrected value.
        DispatcherQueue().TryEnqueue([weak = get_weak()] {
            if (auto self = weak.get()) self->SyncValueControls();
        });
        if (box == CreativityValueBox()) OnJobOptionsChanged();
        else if (box == ToneHighlightsValueBox() || box == ToneShadowsValueBox()) OnToneStrengthChanged();
        else
        {
            OnPostOptionsChanged();
            if (box != KeepTintValueBox()) AdjustMoves(box == ContrastValueBox() ? Adjusted::Contrast : box == SharpenValueBox() ? Adjusted::Sharpen : box == GrainValueBox() ? Adjusted::Grain : Adjusted::Fidelity);
        }
    }

    // ---- the dividers beside the viewer: of the options pane and of the Touch-up panel ------------------------------

    // The narrowest pane at which every drop-down in it shows its longest entry in full: the pane's width minus the
    // drop-down's width is the space around it, and the drop-down needs its longest text plus its own padding and arrow.
    // The Color model list's headings and download rows are never shown in the closed box, and the open list is as wide
    // as it needs to be: not counted.
    void MainWindow::ComputePaneMinimum()
    {
        double const pane = OptionsColumn().ActualWidth();
        double need = 0.0;
        for (ComboBox const& combo : {SharpenMethodCombo(), ColorFixCombo(), ColorRestoreCombo(), ColorModelCombo(), ColorInputCombo()})
        {
            // A drop-down in a closed group has no width: its row is a standard one (16 padding each side, the 108
            // label column, 8 between), so the pane does not change width as the Stills group opens and closes.
            double const comboWidth = combo.ActualWidth() > 0.0 ? combo.ActualWidth() : pane - (16.0 + 108.0 + 8.0 + 16.0);
            if (pane <= 0.0) continue;
            double widest = 0.0;
            size_t index = 0;
            for (auto const& item : combo.Items())
            {
                size_t const i = index++;
                if (combo == ColorModelCombo() && i < m_colorModelIds.size() && (m_colorModelIds[i].empty() || m_colorModelIds[i].starts_with('?'))) continue;
                hstring text;
                if (item == TreatAutoItem()) text = Str(L"TreatAutoGrey"); // the longest that it can say
                else if (auto cbi = item.try_as<ComboBoxItem>()) text = unbox_value_or<hstring>(cbi.Content(), L"");
                else text = unbox_value_or<hstring>(item, L"");
                TextBlock probe;
                probe.Text(text);
                probe.FontFamily(combo.FontFamily());
                probe.FontSize(combo.FontSize());
                probe.Measure({std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()});
                widest = std::max(widest, static_cast<double>(probe.DesiredSize().Width));
            }
            // ComboBox template: 12 left padding, a 38-wide arrow column, 1 border each side, plus 4 to spare.
            double const comboNeed = widest + 12.0 + 38.0 + 2.0 + 4.0;
            need = std::max(need, pane - comboWidth + comboNeed);
        }
        m_paneMin = std::max(kLeastPane, std::ceil(need));
        ApplyPaneWidth(PaneOf(PaneSplitter()));
    }

    MainWindow::SidePane MainWindow::PaneOf(IInspectable const& splitter)
    {
        auto& s = Ctx().settings;
        if (splitter == TouchSplitter()) return {TouchColumn(), TouchSplitter(), TouchSplitterLine(), PaneSide::Right, kLeastPane, &s.touch.paneWidth};
        return {OptionsColumn(), PaneSplitter(), SplitterLine(), PaneSide::Left, m_paneMin, &s.optionsPaneWidth};
    }

    double MainWindow::PaneMaximum(SidePane const& pane) { return MostPane(pane.least, BodyGrid().ActualWidth()); }

    // Applies the remembered width (0 = the default, which is the minimum), held between the minimum and 30 % of the
    // window. The remembered value itself is kept, so a window made larger again gets the wider pane back.
    void MainWindow::ApplyPaneWidth(SidePane const& pane)
    {
        if (pane.least <= 0.0) return;
        double const w = pane.side == PaneSide::Right && !TouchPanelOpen() ? 0.0 : PaneWidth(*pane.kept, pane.least, BodyGrid().ActualWidth());
        if (std::fabs(pane.column.Width().Value - w) > 0.25) pane.column.Width(GridLengthHelper::FromPixels(w));
    }

    void MainWindow::SetPaneWidth(SidePane const& pane, double requested)
    {
        *pane.kept = PaneToKeep(requested, pane.least, BodyGrid().ActualWidth());
        ApplyPaneWidth(pane);
    }

    void MainWindow::OnBodySizeChanged(IInspectable const&, SizeChangedEventArgs const&)
    {
        for (auto const& splitter : {PaneSplitter(), TouchSplitter()}) ApplyPaneWidth(PaneOf(splitter));
        // Not all the texts of the buttons above fit into a narrow window: the longest gives way there, then another (their names and tooltips have them).
        double const text = Windows::UI::ViewManagement::UISettings().TextScaleFactor();
        auto const give = [&](UIElement const& of, double width) { of.Visibility(BodyGrid().ActualWidth() < ToolbarWidth(width, text) ? Visibility::Collapsed : Visibility::Visible); };
        give(DownloadModelsText(), kFullToolbar);
        give(TouchUpText(), kShortToolbar);
        give(AdvancedText(), kLeastToolbar);
    }

    void MainWindow::OnSplitterPressed(IInspectable const& sender, Input::PointerRoutedEventArgs const& e)
    {
        auto point = e.GetCurrentPoint(BodyGrid());
        if (!point.Properties().IsLeftButtonPressed()) return;
        SidePane const pane = PaneOf(sender);
        pane.splitter.CapturePointer(e.Pointer()); // the Thumb has normally captured it already
        m_splitDragging = true;
        m_splitStartX = point.Position().X;
        m_splitStartWidth = pane.column.ActualWidth();
        pane.line.Width(3);
        pane.splitter.Focus(FocusState::Pointer);
        e.Handled(true);
    }

    void MainWindow::OnSplitterMoved(IInspectable const& sender, Input::PointerRoutedEventArgs const& e)
    {
        if (!m_splitDragging) return;
        double const x = e.GetCurrentPoint(BodyGrid()).Position().X;
        SidePane const pane = PaneOf(sender);
        SetPaneWidth(pane, PaneMoved(pane.side, m_splitStartWidth, x - m_splitStartX));
        e.Handled(true);
    }

    void MainWindow::OnSplitterReleased(IInspectable const& sender, Input::PointerRoutedEventArgs const& e)
    {
        if (!m_splitDragging) return;
        PaneOf(sender).splitter.ReleasePointerCapture(e.Pointer());
        m_splitDragging = false;
        e.Handled(true);
    }

    void MainWindow::OnSplitterCaptureLost(IInspectable const& sender, Input::PointerRoutedEventArgs const&)
    {
        m_splitDragging = false;
        PaneOf(sender).line.Width(1);
    }

    void MainWindow::OnSplitterEntered(IInspectable const& sender, Input::PointerRoutedEventArgs const&)
    {
        PaneOf(sender).line.Width(3);
    }

    void MainWindow::OnSplitterExited(IInspectable const& sender, Input::PointerRoutedEventArgs const&)
    {
        if (!m_splitDragging) PaneOf(sender).line.Width(1);
    }

    // Left and Right move the divider by 16 effective pixels, Home and End go to the narrowest and widest pane.
    void MainWindow::OnSplitterKeyDown(IInspectable const& sender, Input::KeyRoutedEventArgs const& e)
    {
        using Windows::System::VirtualKey;
        SidePane const pane = PaneOf(sender);
        double const w = pane.column.ActualWidth();
        switch (e.Key())
        {
        case VirtualKey::Left: SetPaneWidth(pane, PaneMoved(pane.side, w, -kPaneStep)); break;
        case VirtualKey::Right: SetPaneWidth(pane, PaneMoved(pane.side, w, kPaneStep)); break;
        case VirtualKey::Home: SetPaneWidth(pane, pane.least); break;
        case VirtualKey::End: SetPaneWidth(pane, PaneMaximum(pane)); break;
        default: return;
        }
        e.Handled(true);
    }

    void MainWindow::OnSplitterDoubleTapped(IInspectable const& sender, Input::DoubleTappedRoutedEventArgs const& e)
    {
        SidePane const pane = PaneOf(sender);
        SetPaneWidth(pane, pane.least);
        e.Handled(true);
    }

    void MainWindow::OnSeedChanged(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        double v = e.NewValue();
        if (!std::isfinite(v))
        {
            box.Value(static_cast<double>(Ctx().settings.options.seed)); // an emptied box returns to the last value
            return;
        }
        int64_t seed = static_cast<int64_t>(std::llround(v));
        if (seed < -1) seed = -1;
        Ctx().settings.options.seed = seed;
        if (static_cast<double>(seed) != v) box.Value(static_cast<double>(seed));
        OnJobOptionsChanged();
    }

    void MainWindow::OnDiceClick(IInspectable const&, RoutedEventArgs const&)
    {
        static std::mt19937_64 rng{std::random_device{}()};
        int64_t seed = static_cast<int64_t>(rng() % 4294967296ull);
        Ctx().settings.options.seed = seed;
        m_loading = true;
        SeedBox().Value(static_cast<double>(seed));
        m_loading = false;
        OnJobOptionsChanged();
    }

    void MainWindow::OnComboChanged(IInspectable const& sender, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        auto combo = sender.as<ComboBox>();
        int32_t i = combo.SelectedIndex();
        if (i < 0) return;
        auto& o = Ctx().settings.options;
        if (combo == SharpenMethodCombo()) o.sharpenMethod = static_cast<SharpenMethod>(i);
        else if (combo == ColorFixCombo()) o.colorFix = static_cast<ColorFix>(i);
        else if (combo == SkinTonesCombo())
        {
            o.skinTones = static_cast<SkinTones>(i);
            ReleaseSkinFinder();
        }
        else if (combo == ColorRestoreCombo() || combo == ColorModelCombo() || combo == ColorInputCombo())
        {
            std::wstring const jobs = JobKey(0); // of the pictures
            if (combo == ColorInputCombo()) o.colorInput = static_cast<ColorInput>(i);
            else if (combo == ColorRestoreCombo())
                o.colorRestore = i == 0 ? ColorRestoreMode::Auto : i == 1 ? ColorRestoreMode::Always : ColorRestoreMode::Never;
            else if (size_t(i) < m_colorModelIds.size() && m_colorModelIds[size_t(i)].starts_with('?')) return OnColorDownloadRow(i);
            else if (size_t(i) < m_colorModelIds.size() && !m_colorModelIds[size_t(i)].empty()) o.colorModel = m_colorModelIds[size_t(i)];
            UpdateColorUi();
            ReleaseColorizer();
            // The same for an adapter; one chosen anew colours the shown file again even after a Cancel. A guided colorizer: other tiles.
            if (JobKey(0) != jobs) OnToneChanged();
            else OnColorStepsChanged();
            return;
        }
        else if (combo == ResizeModeCombo())
        {
            bool const was = o.resize.mode == ResizeMode::Auto;
            o.resize.mode = static_cast<ResizeMode>(i);
            // Entering or leaving Auto: its Creativity and Sharpen off, or the ordinary values back.
            if (was != (o.resize.mode == ResizeMode::Auto))
            {
                UpdateScaleButtons();
                SyncValueControls();
                OnPostOptionsChanged();
            }
        }
        else if (combo == ResizeFitCombo()) o.resize.fit = static_cast<FitMode>(i);
        else if (combo == ResizeConditionCombo()) o.resize.condition = static_cast<ResizeCondition>(i);
        UpdateResizeUi();
        if (combo == ColorFixCombo() && EarlierPasses(o) > 0) OnJobOptionsChanged(); // it is in the passes before the last one
        else if (combo == SharpenMethodCombo() || combo == ColorFixCombo() || combo == SkinTonesCombo()) OnPostOptionsChanged(true);
        else OnJobOptionsChanged();
    }

    // After the choice that closes it, which may come just before or just after.
    void MainWindow::OnColorModelListClosed(IInspectable const&, IInspectable const&)
    {
        DispatcherQueue().TryEnqueue(Microsoft::UI::Dispatching::DispatcherQueuePriority::Low, [weak = get_weak()] {
            if (auto self = weak.get()) self->m_colorListOpen = self->ColorModelCombo().IsDropDownOpen();
        });
    }

    // The download row of the Color model list: the model stays the one it was. Chosen in the open list the row opens the
    // downloads; the arrow keys over the closed list, which choose every row they come to, step over it.
    void MainWindow::OnColorDownloadRow(int32_t row)
    {
        // Later: the list is in the middle of its own change of the selection.
        DispatcherQueue().TryEnqueue([weak = get_weak(), row, open = m_colorListOpen] {
            auto self = weak.get();
            if (!self || self->m_closing || size_t(row) >= self->m_colorModelIds.size()) return;
            ComboBox const combo = self->ColorModelCombo();
            auto const& ids = self->m_colorModelIds;
            self->UpdateColorUi();
            if (open)
            {
                self->OpenSettings(true, false, PageGroup::Colors);
                return;
            }
            int32_t const step = row > combo.SelectedIndex() ? 1 : -1;
            for (int32_t i = row + step; i >= 0 && size_t(i) < ids.size(); i += step)
                if (!ids[size_t(i)].empty() && !ids[size_t(i)].starts_with('?') && combo.Items().GetAt(uint32_t(i)).as<ComboBoxItem>().IsEnabled())
                    return combo.SelectedIndex(i);
        });
    }

    void MainWindow::OnResizeNumberChanged(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        auto& r = Ctx().settings.options.resize;
        double v = e.NewValue();
        int32_t& field = box == ResizeWidthBox() ? r.width : r.height;
        if (!std::isfinite(v))
        {
            box.Value(field);
            return;
        }
        field = std::clamp(static_cast<int32_t>(std::lround(v)), 16, 65536);
        UpdateResizeUi();
        OnJobOptionsChanged();
    }

    void MainWindow::UpdateResizeUi()
    {
        auto const& r = Ctx().settings.options.resize;
        auto const& b = Ctx().settings.options.buckets;
        bool const automatic = r.mode == ResizeMode::Auto;
        bool none = r.mode == ResizeMode::None || automatic || r.mode == ResizeMode::TrueSize; // Auto: the width, height, fit and condition do not apply
        bool side = r.mode == ResizeMode::LongestSide || r.mode == ResizeMode::ShortestSide;
        // Fields that do not apply are hidden (UI design 3.3).
        ResizeWidthBox().Visibility(r.mode == ResizeMode::Width || r.mode == ResizeMode::WidthAndHeight || side ? Visibility::Visible : Visibility::Collapsed);
        ResizeWidthBox().Header(box_value(side ? Str(L"ResizeSideHeader") : Str(L"ResizeWidthHeader")));
        ResizeHeightBox().Visibility(r.mode == ResizeMode::Height || r.mode == ResizeMode::WidthAndHeight ? Visibility::Visible : Visibility::Collapsed);
        ResizeFitCombo().Visibility(r.mode == ResizeMode::WidthAndHeight ? Visibility::Visible : Visibility::Collapsed);
        ResizeBackSwitch().IsEnabled(!automatic); // Auto: the result is exactly its bucket
        ResizeBackAutoNote().Visibility(automatic ? Visibility::Visible : Visibility::Collapsed);
        TrueSizeKeepBox().Visibility(r.mode == ResizeMode::TrueSize ? Visibility::Visible : Visibility::Collapsed);
        ResizeConditionCombo().Visibility(none ? Visibility::Collapsed : Visibility::Visible);

        std::wstring state;
        switch (r.mode)
        {
        case ResizeMode::None: state = Str(L"ResizeStateNone"); break;
        case ResizeMode::Width: state = StrF(L"ResizeStateWidth", {std::to_wstring(r.width)}); break;
        case ResizeMode::Height: state = StrF(L"ResizeStateHeight", {std::to_wstring(r.height)}); break;
        case ResizeMode::WidthAndHeight: state = StrF(L"ResizeStateBoth", {std::to_wstring(r.width), std::to_wstring(r.height)}); break;
        case ResizeMode::LongestSide: state = StrF(L"ResizeStateLongest", {std::to_wstring(r.width)}); break;
        case ResizeMode::ShortestSide: state = StrF(L"ResizeStateShortest", {std::to_wstring(r.width)}); break;
        case ResizeMode::Auto: state = StrF(L"ResizeStateAuto", {std::to_wstring(b.resolution)}); break;
        }
        if (r.mode == ResizeMode::TrueSize) state = Str(L"ResizeStateTrueSize");
        ResizeStateText().Text(state);
        ResizeAutoSummary().Visibility(automatic ? Visibility::Visible : Visibility::Collapsed);
        if (automatic)
            ResizeAutoSummary().Text(StrF(L"ResizeAutoSummary", {std::wstring(Str(b.trainer == Trainer::Musubi ? L"TrainerMusubi/Content" : L"TrainerAiToolkit/Content")),
                                                                  std::to_wstring(b.resolution)}));
        UpdateSizesText();
    }

    void MainWindow::OnResizeExpanding(Expander const&, ExpanderExpandingEventArgs const&)
    {
        if (!m_loading) Ctx().settings.resizeExpanded = true;
    }

    void MainWindow::OnResizeCollapsed(Expander const&, ExpanderCollapsedEventArgs const&)
    {
        if (!m_loading) Ctx().settings.resizeExpanded = false;
    }

    void MainWindow::OnParallelChanged(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        double v = e.NewValue();
        if (!std::isfinite(v))
        {
            box.Value(Ctx().settings.filesInParallel);
            return;
        }
        Ctx().settings.filesInParallel = std::clamp(static_cast<int32_t>(std::lround(v)), 1, 8);
    }

    // Only what is saved or copied changes: the viewer goes on showing the upscale at its full size.
    void MainWindow::OnResizeBackToggled(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        Ctx().settings.options.resizeBack = ResizeBackSwitch().IsOn();
        UpdateSizesText();
        NoteStep();
    }

    void MainWindow::OnSaveAutoToggled(IInspectable const&, RoutedEventArgs const&)
    {
        if (!m_loading) Ctx().settings.saveAutomatically = SaveAutoSwitch().IsOn();
    }

    // ---- settings dialog ---------------------------------------------------------------------------------------

    Windows::Foundation::IAsyncAction MainWindow::OnSettingsClick(IInspectable const&, RoutedEventArgs const&)
    {
        OpenSettings(false);
        co_return;
    }

    winrt::fire_and_forget MainWindow::OpenSettings(bool downloads, bool video, std::optional<PageGroup> wanted, bool remote)
    {
        if (m_settingsOpen) co_return;
        EndEdits();
        m_settingsOpen = true;
        auto strong = get_strong();
        hstring failure;
        bool newKey = false;
        try
        {
            SRUpscale::SettingsDialog dialog;
            auto impl = get_self<implementation::SettingsDialog>(dialog);
            impl->SetHost(this);
            if (downloads) impl->ShowDownloads(wanted);
            else if (video) impl->ShowVideo();
            else if (remote) impl->ShowRemote();
            impl->SetRemoteRun(m_remoteRunning);
            dialog.XamlRoot(Content().XamlRoot());
            dialog.RequestedTheme(RootGrid().RequestedTheme());
            // As high as fits beside its title and Close (190): a dialog cuts off what is too high for the window, down to 900 x 600.
            auto const fit = [impl, body = dialog.Content().as<FrameworkElement>()](XamlRoot const& root, auto const&) {
                double const height = std::clamp(static_cast<double>(root.Size().Height) - 190.0, 340.0, 520.0);
                body.Height(height);
                impl->DownloadsScroll().MaxHeight(height < 450 ? 36 : 104); // one row, or the list of models has no room
            };
            XamlRoot const root = dialog.XamlRoot();
            fit(root, nullptr);
            auto const resized = root.Changed(auto_revoke, fit);
            auto result = co_await dialog.ShowAsync();
            newKey = impl->KeyChanged();
            OutputDebugStringW((L"SRUpscale: settings dialog closed, result " + std::to_wstring(static_cast<int>(result)) + L"\n").c_str());
        }
        catch (hresult_error const& e)
        {
            failure = e.message();
        }
        m_settingsOpen = false;
        if (!failure.empty()) ShowMessage(failure, InfoBarSeverity::Error);
        SaveSettingsOrSay();
        RefreshModelList();
        FileFormatCombo().SelectedIndex(static_cast<int32_t>(Ctx().settings.outputFormat)); // it can be set there too
        UpdateResizeUi(); // the summary of Auto (training buckets) names the settings of Settings > Advanced
        SyncValueControls(); // Fidelity is shown or hidden
        OnJobOptionsChanged(); // overlap, the engine choices and the bucket settings make the tiles too
        RecheckVideoSizes();   // the encoder chosen there decides which sizes can be written
        UpdateVideoUi();       // the Videos group names the codec, container and encoder chosen there
        // Another vast.ai key: what was rented earlier can be looked for with it.
        if (newKey && !m_closing && !m_remoteRunning && RemoteBackend() != RemoteMode::Refused && RemoteKey() == VastKeyState::Found)
        {
            EnsureRemote();
            LookForLeftovers();
        }
    }

    void MainWindow::OnAcceleratorOpen(Input::KeyboardAccelerator const&, Input::KeyboardAcceleratorInvokedEventArgs const& e)
    {
        e.Handled(true);
        OnOpenClick(nullptr, nullptr);
    }
    void MainWindow::OnAcceleratorOpenFolder(Input::KeyboardAccelerator const&, Input::KeyboardAcceleratorInvokedEventArgs const& e)
    {
        e.Handled(true);
        OnOpenFolderClick(nullptr, nullptr);
    }
    void MainWindow::OnAcceleratorSaveAs(Input::KeyboardAccelerator const&, Input::KeyboardAcceleratorInvokedEventArgs const& e)
    {
        e.Handled(true);
        if (SaveAsButton().IsEnabled()) OnSaveAsClick(nullptr, nullptr);
    }
    void MainWindow::OnAcceleratorUpscale(Input::KeyboardAccelerator const&, Input::KeyboardAcceleratorInvokedEventArgs const& e)
    {
        e.Handled(true);
        // It only starts: Esc and the button stop a run, a rented GPU the button alone.
        auto const starts = [](MainWindow& w) { return !w.m_running && !w.OtherRun() && !w.ColoringWaited() && w.UpscaleButton().IsEnabled(); };
        if (!starts(*this)) return;
        if (!Input::FocusManager::GetFocusedElement(Content().XamlRoot()).try_as<TextBox>())
        {
            OnUpscaleClick(nullptr, nullptr);
            return;
        }
        // A number box takes its text over when it loses the focus: first that, then the run with the number typed.
        ViewerPanel().Focus(FocusState::Programmatic);
        DispatcherQueue().TryEnqueue(Microsoft::UI::Dispatching::DispatcherQueuePriority::Low, [weak = get_weak(), starts] {
            if (auto self = weak.get(); self && !self->m_closing && starts(*self)) self->OnUpscaleClick(nullptr, nullptr);
        });
    }
    // Ctrl+V pastes files into the queue, except in a text field, which pastes text as usual.
    void MainWindow::OnAcceleratorPaste(Input::KeyboardAccelerator const&, Input::KeyboardAcceleratorInvokedEventArgs const& e)
    {
        if (Input::FocusManager::GetFocusedElement(Content().XamlRoot()).try_as<TextBox>()) return;
        e.Handled(true);
        PasteFromClipboard();
    }

    void MainWindow::ShowMessage(hstring const& text, InfoBarSeverity severity)
    {
        m_restoreShown = false;
        MessageBar().Severity(severity);
        MessageBar().Message(text);
        MessageBar().Content(nullptr);
        ToolTipService::SetToolTip(MessageBar(), nullptr); // ShowProblem gives one
        MessageBar().IsOpen(true);
    }

    // For a choice the user has just made; the settings saved in passing (at closing, say) are not worth a message.
    void MainWindow::SaveSettingsOrSay()
    {
        if (!Ctx().Save()) ShowMessage(StrF(L"MsgSettingsNotSaved", {Ctx().settingsPath}), InfoBarSeverity::Warning);
    }
}
