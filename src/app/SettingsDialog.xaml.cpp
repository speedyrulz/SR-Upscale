#include "pch.h"
#include "SettingsDialog.xaml.h"
#if __has_include("SettingsDialog.g.cpp")
#include "SettingsDialog.g.cpp"
#endif

#include "Announce.h"
#include "AppContext.h"
#include "Buckets.h"
#include "MemoryCheck.h"
#include "ModuleVideo.h"
#include "Pickers.h"
#include "RemoteHost.h"
#include "RemotePlan.h"
#include "SendTo.h"
#include "CrashLog.h"
#include "VastWin.h"
#include "Looks.h"

#include <shlobj.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;
namespace fs = std::filesystem;

namespace winrt::SRUpscale::implementation
{
    SettingsDialog::SettingsDialog()
    {
    }

    void SettingsDialog::InitializeComponent()
    {
        SettingsDialogT::InitializeComponent();
        Title(box_value(Str(L"SettingsTitle")));
        CloseButtonText(Str(L"SettingsClose"));
        LoadFromSettings();
        LoadAbout();
        Closed([weak = get_weak()](auto const&, auto const&) {
            auto self = weak.get();
            if (!self) return;
            self->StopKeyTest();
            self->RemoteKeyBox().Password(L"");
        });
    }

    HWND SettingsDialog::OwnerWindow() { return Ctx().mainHwnd; }

    void SettingsDialog::OnSectionChanged(SelectorBar const& bar, SelectorBarSelectionChangedEventArgs const&)
    {
        auto item = bar.SelectedItem();
        hstring tag = item ? unbox_value<hstring>(item.Tag()) : L"models";
        ModelsPanel().Visibility(tag == L"models" ? Visibility::Visible : Visibility::Collapsed);
        OutputPanel().Visibility(tag == L"output" ? Visibility::Visible : Visibility::Collapsed);
        VideoPanel().Visibility(tag == L"video" ? Visibility::Visible : Visibility::Collapsed);
        EnginePanel().Visibility(tag == L"engine" ? Visibility::Visible : Visibility::Collapsed);
        RemotePanel().Visibility(tag == L"remote" ? Visibility::Visible : Visibility::Collapsed);
        ThemePanel().Visibility(tag == L"theme" ? Visibility::Visible : Visibility::Collapsed);
        AdvancedPanel().Visibility(tag == L"advanced" ? Visibility::Visible : Visibility::Collapsed);
        AboutPanel().Visibility(tag == L"about" ? Visibility::Visible : Visibility::Collapsed);
    }

    void SettingsDialog::LoadFromSettings()
    {
        m_loading = true;
        auto const& s = Ctx().settings;
        OutputLocationRadios().SelectedIndex(static_cast<int32_t>(s.outputLocation)); // in the order of OutputLocation
        SuffixBox().Text(s.suffix);
        OutputFolderBox().Text(s.outputFolder);
        TreeCopyFolderBox().Text(s.treeCopyFolder);
        GreySwitch().IsOn(s.saveGreyAsGreyscale);
        SendToSwitch().IsOn(SendToIsThis(Ctx().launcherPath)); // not a stored setting: whether the shortcut is there
        FormatCombo().SelectedIndex(static_cast<int32_t>(s.outputFormat));
        JpegQualityBox().NumberFormatter(MakeValueFormatter(0)); // whole numbers: a typed 92.4 shows and counts as 92
        JpegQualityBox().Value(s.jpegQuality);
        VideoFormatCombo().SelectedIndex(static_cast<int32_t>(s.video.container));
        AfterInterruptedRadios().SelectedIndex(static_cast<int32_t>(s.video.afterInterrupted));
        FlashAttentionSwitch().IsOn(s.flashAttention);
        Int8AttentionSwitch().IsOn(s.int8Attention);
        Int8FusedSwitch().IsOn(s.int8Fused);
        FastVaeSwitch().IsOn(s.fastVae);
        TilePipelineSwitch().IsOn(s.tilePipeline);
        OverlapValueBox().NumberFormatter(MakeValueFormatter(2));
        ShowOverlap();
        for (uint32_t i = TilingCombo().Items().Size(); i-- > 0;)
        {
            hstring const name = unbox_value<hstring>(TilingCombo().Items().GetAt(i).as<ComboBoxItem>().Tag());
            if (name == to_hstring(TilingName(s.tiling))) TilingCombo().SelectedIndex(int32_t(i));
            else if (kWorkerTakesArea && name == to_hstring(TilingName(Tiling::Fitted896))) TilingCombo().Items().RemoveAt(i); // else RemoteTilesHere names it
        }
        LookCombo().SelectedIndex(static_cast<int32_t>(s.look));
        ListColors();
        VaePrecisionCombo().SelectedIndex(static_cast<int32_t>(s.vaePrecision)); // in the order of VaePrecision
        VersionsBox().Value(s.earlierVersions);
        LoadOnDemandSwitch().IsOn(s.loadOnDemand);
        RecolorStrengthBox().NumberFormatter(MakeValueFormatter(0));
        RecolorStrengthBox().Value(s.options.recolorStrength);
        MaskExpansionBox().NumberFormatter(MakeValueFormatter(0));
        MaskFeatheringBox().NumberFormatter(MakeValueFormatter(0));
        ShowMaskEdge();
        ShowFidelitySwitch().IsOn(s.showFidelity);
        AskAgainButton().IsEnabled(!s.silenced.empty());
        CrashLogSwitch().IsOn(s.crashLog);
        BuildGpuList();
        auto const& b = s.options.buckets;
        TrainerCombo().SelectedIndex(static_cast<int32_t>(b.trainer));
        for (int32_t tier : kTiers) ResolutionCombo().Items().Append(box_value(StrF(L"TierItem", {std::to_wstring(tier)})));
        ResolutionCombo().SelectedIndex(int32_t(std::find(std::begin(kTiers), std::end(kTiers), b.resolution) - std::begin(kTiers)));
        TooSmallCombo().SelectedIndex(static_cast<int32_t>(b.tooSmall));
        FaithfulCombo().SelectedIndex(static_cast<int32_t>(b.faithful));
        DetailSlider().Value(b.slider);
        RemotePerHourBox().NumberFormatter(MakeValueFormatter(2));
        RemotePerHourBox().Value(s.remote.maxPerHour);
        RemotePerRunBox().NumberFormatter(MakeValueFormatter(2));
        RemotePerRunBox().Value(s.remote.maxPerRun);
        RemoteIgnoredBrowse().Content(box_value(Str(L"ModelsFolderBrowse/Content"))); // not its x:Uid: that names the models folder
        Automation::AutomationProperties::SetName(RemoteIgnoredBrowse(), Str(L"RemoteIgnoredBrowseName"));
        m_loading = false;
        UpdateOutputUi();
        UpdateVideoUi();
        UpdateMinimumTiers();
        UpdateRemoteKeyUi();
        UpdateRemoteIgnored();
    }

    // ---- models ------------------------------------------------------------------------------------------------

    void SettingsDialog::SetHost(ModelsHost* host)
    {
        m_host = host;
        if (!m_host) return;
        m_host->SetModelsListener([weak = get_weak()](bool catalogChanged) {
            auto self = weak.get();
            if (!self) return;
            if (catalogChanged) self->RefreshModels();
            else self->UpdateDownloadRows();
        });
        Closed([weak = get_weak()](auto const&, auto const&) {
            auto self = weak.get();
            if (!self || !self->m_host) return;
            self->m_host->SetModelsListener(nullptr);
            if (std::exchange(self->m_lookWaits, false)) self->m_host->LookChanged(); // chosen just before
            self->m_host = nullptr;
        });
        RefreshModels();
    }

    namespace
    {
        Microsoft::UI::Xaml::Style NamedStyle(wchar_t const* name)
        {
            return Application::Current().Resources().Lookup(box_value(name)).as<Microsoft::UI::Xaml::Style>();
        }

        // A row of the list: a title and a caption on the left, `right` (a button, progress) on the right.
        Grid ListRow(std::wstring const& title, std::wstring const& caption, UIElement const& right, std::wstring const& tooltip = {})
        {
            Grid row;
            row.Padding({4, 6, 4, 6});
            row.ColumnSpacing(12);
            ColumnDefinition c0, c1;
            c0.Width(GridLengthHelper::FromValueAndType(1, GridUnitType::Star));
            c1.Width(GridLengthHelper::Auto());
            row.ColumnDefinitions().Append(c0);
            row.ColumnDefinitions().Append(c1);
            StackPanel left;
            TextBlock name;
            name.Text(title);
            name.Style(NamedStyle(L"BodyStrongTextBlockStyle"));
            left.Children().Append(name);
            if (!caption.empty())
            {
                TextBlock where;
                where.Text(caption);
                where.Style(NamedStyle(L"SecondaryCaptionStyle"));
                where.TextTrimming(TextTrimming::CharacterEllipsis);
                if (!tooltip.empty()) ToolTipService::SetToolTip(where, box_value(tooltip));
                left.Children().Append(where);
            }
            row.Children().Append(left);
            if (right)
            {
                Grid::SetColumn(right.as<FrameworkElement>(), 1);
                right.as<FrameworkElement>().VerticalAlignment(VerticalAlignment::Center);
                row.Children().Append(right);
            }
            Automation::AutomationProperties::SetName(row, hstring(title));
            return row;
        }
    }

    // The checkpoints found and the VAE (UI design 8). The list comes from the main window's scan: what the engine
    // identified, not file names. Downloads are one line under it, not a button per file (RefreshDownloadChoice).
    void SettingsDialog::RefreshModels()
    {
        ModelList().Items().Clear();
        auto const& s = Ctx().settings;
        ModelsFolderBox().Text(Ctx().ModelsFolder());
        ModelsFolderReset().IsEnabled(!s.modelsFolder.empty());
        if (!m_host) return;
        // The fused INT8 kernels apply to INT8 files only (UI design 8): greyed out for a BF16 model.
        ModelFile const* selected = m_host->Selected();
        Int8FusedSwitch().IsEnabled(!selected || selected->info.precision == SRUP_PRECISION_INT8_CONVROT);
        ModelCatalog const& c = m_host->Catalog();
        std::wstring const vaeFolder = !s.vaeFolder.empty() ? Ctx().ResolvedPath(s.vaeFolder) : c.vaeFolder;
        VaeFolderBox().Text(vaeFolder);
        VaeFolderAuto().IsEnabled(s.vaeFolderManual);

        if (c.folderMissing)
        {
            TextBlock t;
            t.Text(StrF(c.createError.empty() ? L"ModelComboFolderMissing" : L"ModelStatusCannotCreate", {c.modelsFolder}));
            t.Margin({12, 8, 12, 8});
            t.TextWrapping(TextWrapping::Wrap);
            ModelList().Items().Append(t);
        }
        // Each model with the graphics memory the engine's estimate gives for it with the engine settings here (UI
        // design 7), before its path.
        srup_int8_path const int8 = s.int8Fused ? SRUP_INT8_DEFAULT : SRUP_INT8_DEQUANT;
        srup_attention const attention = s.int8Attention ? SRUP_ATTENTION_INT8 : s.flashAttention ? SRUP_ATTENTION_FLASH2 : SRUP_ATTENTION_MEA;
        for (auto const& m : c.transformers)
        {
            srup_memory_estimate e{};
            std::wstring caption = m.path;
            if (!c.vae.path.empty() && EstimateMemory(Ctx().engine, m.info, c.vae.info, int8, attention, nullptr, e) && e.device_total)
                caption = std::wstring(StrF(L"ModelRowCaption", {FormatBytes(e.device_total), m.path}));
            ModelList().Items().Append(ListRow(DescribeModel(m.info), caption, nullptr, m.path));
        }
        if (!c.vae.path.empty())
            ModelList().Items().Append(ListRow(StrF(L"VaeRowTitle", {FormatBytes(c.vae.info.file_bytes)}).c_str(), c.vae.path, nullptr, c.vae.path));
        else ModelList().Items().Append(ListRow(std::wstring(Str(L"VaeRowMissing")), std::wstring(Str(L"VaeRowMissingCaption")), nullptr));
        // TAEF1, the fast VAE (Settings > Engine), when found; while missing it is offered with the other downloads.
        if (!c.tinyVae.path.empty())
            ModelList().Items().Append(ListRow(StrF(L"Taef1RowTitle", {FormatBytes(c.tinyVae.info.file_bytes)}).c_str(), c.tinyVae.path, nullptr, c.tinyVae.path));

        if (c.transformers.empty() && !c.folderMissing)
        {
            TextBlock t;
            t.Text(Str(L"ModelListEmpty"));
            t.Margin({12, 8, 12, 8});
            t.TextWrapping(TextWrapping::Wrap);
            ModelList().Items().Append(t);
        }
        m_offered.clear(); // the list changed: the choice is made again
        UpdateDownloadRows();
    }

    DownloadFile const* SettingsDialog::ChosenDownload() const
    {
        int32_t const i = const_cast<SettingsDialog*>(this)->DownloadCombo().SelectedIndex();
        if (i < 0 || i >= static_cast<int32_t>(m_offered.size())) return nullptr;
        return &DownloadAt(m_offered[i]);
    }

    // The files of the catalogue that are neither here nor under way, each "name, size, graphics memory", the
    // suggested upscaler first (UI design 7). Rebuilt only when that set changes, so an open list is left alone.
    void SettingsDialog::RefreshDownloadChoice()
    {
        if (!m_host) return;
        if (m_host->CatalogPending() && DownloadCombo().Items().Size() > 0) return; // as it was until the scan is done
        std::vector<int> offered;
        if (!m_host->CatalogPending())
            for (auto const& f : DownloadFiles())
                if (!m_host->Installed(f) && !m_host->DownloadState(f)) offered.push_back(DownloadKey(f));
        bool const changed = offered != m_offered || DownloadCombo().Items().Size() != offered.size();
        if (changed)
        {
            DownloadFile const* before = ChosenDownload();
            m_offered = offered;
            bool const loading = m_loading;
            m_loading = true;
            DownloadCombo().Items().Clear();
            int32_t select = m_offered.empty() ? -1 : 0;
            for (size_t i = 0; i < m_offered.size(); ++i)
            {
                DownloadFile const& f = DownloadAt(m_offered[i]);
                DownloadCombo().Items().Append(box_value(hstring(DownloadChoiceText(f))));
                if (before && &f == before) select = static_cast<int32_t>(i);
            }
            DownloadCombo().SelectedIndex(select);
            m_loading = loading;
        }
        bool const any = !m_offered.empty();
        DownloadCombo().IsEnabled(any);
        DownloadCombo().PlaceholderText(Str(any ? L"DownloadComboPlaceholder" : m_host->CatalogPending() ? L"ModelStatusScanning" : L"DownloadComboNone"));
        DownloadFile const* chosen = ChosenDownload();
        DownloadButton().IsEnabled(chosen != nullptr);
        std::wstring note = chosen ? DownloadNoteText(*chosen) : std::wstring();
        if (chosen)
            if (DownloadFile const* need = m_host->Needed(*chosen))
                note += (note.empty() ? L"" : L" ") + std::wstring(StrF(L"DownloadNoteNeeds", {DownloadName(*need), FormatBytes(need->bytes)}));
        DownloadNote().Text(note);
        DownloadNote().Visibility(note.empty() ? Visibility::Collapsed : Visibility::Visible);
    }

    void SettingsDialog::OnDownloadChoiceChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (!m_loading) RefreshDownloadChoice();
    }

    void SettingsDialog::OnDownloadClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (DownloadFile const* f = ChosenDownload(); f && m_host) m_host->StartDownload(*f);
    }

    void SettingsDialog::ShowVideo()
    {
        // The bar takes its section from the items' IsSelected as it loads (Models is marked so in the XAML).
        ModelsSectionItem().IsSelected(false);
        VideoSectionItem().IsSelected(true);
        SectionBar().SelectedItem(VideoSectionItem());
        Opened([weak = get_weak()](auto const&, auto const&) {
            auto self = weak.get();
            if (!self) return;
            self->SectionBar().SelectedItem(self->VideoSectionItem());
            self->VideoCodecCombo().Focus(FocusState::Programmatic);
        });
    }

    void SettingsDialog::ShowRemote()
    {
        ModelsSectionItem().IsSelected(false);
        RemoteSectionItem().IsSelected(true);
        SectionBar().SelectedItem(RemoteSectionItem());
        Opened([weak = get_weak()](auto const&, auto const&) {
            auto self = weak.get();
            if (!self) return;
            self->SectionBar().SelectedItem(self->RemoteSectionItem());
            self->RemoteKeyBox().Focus(FocusState::Programmatic);
        });
    }

    // ---- the list of signals and styles ------------------------------------------------------------------------

    // The files of the list's row that `f` begins which are not here yet and not coming. A signal has one for each model: those of the
    // models that are here, with none here the 4B one's.
    std::vector<DownloadFile const*> SettingsDialog::RowFiles(DownloadFile const& f) const
    {
        std::vector<DownloadFile const*> out;
        auto const row = [&](DownloadFile const& o) { return &o == &f || SameRow(o, f); };
        bool const none = !m_host->HasModel(SRUP_VARIANT_4B) && !m_host->HasModel(SRUP_VARIANT_FLASH);
        auto const suits = [&](DownloadFile const& o) { return m_host->HasModel(o.variant) || (none && o.variant == SRUP_VARIANT_4B); };
        auto const& files = m_host->Page().files;
        bool const some = std::any_of(files.begin(), files.end(), [&](DownloadFile const* o) { return row(*o) && suits(*o); });
        for (DownloadFile const* o : files)
            if (row(*o) && (!some || suits(*o)) && !m_host->Installed(*o) && !m_host->DownloadState(*o)) out.push_back(o);
        return out;
    }

    // The files of the project's page in its groups, each with a check box, its size and whether it is here. The page is
    // read when the list is opened (OnPageOpening), so the application goes online only when asked.
    void SettingsDialog::RefreshPage()
    {
        if (!m_host) return;
        PageView const& page = m_host->Page();
        bool const reading = page.state == PageState::Reading;
        std::wstring shown;
        auto stateOf = [this](DownloadFile const& f) {
            if (RowFiles(f).empty()) return m_host->DownloadState(f) ? L'd' : L'i';
            return m_host->Superseded(f) ? L's' : L'-';
        };
        for (DownloadFile const* f : page.files) shown += std::to_wstring(DownloadKey(*f)) + stateOf(*f);
        if (shown != m_pageShown)
        {
            m_pageShown = shown;
            m_pageBoxes.clear();
            m_pageEarlier.clear();
            PageRows().Children().Clear();
            PageGroup group = PageGroup::None;
            for (size_t i = 0; i < page.files.size(); ++i)
            {
                DownloadFile const* const f = page.files[i];
                if (i && SameRow(*page.files[i - 1], *f)) continue; // for the other model: in the row above
                if (f->group != group)
                {
                    group = f->group;
                    TextBlock heading;
                    heading.Text(PageGroupName(group));
                    heading.Style(NamedStyle(L"BodyStrongTextBlockStyle"));
                    heading.Margin({0, PageRows().Children().Size() ? 10.0 : 0.0, 0, 0});
                    heading.Tag(box_value(static_cast<int32_t>(group)));
                    Automation::AutomationProperties::SetHeadingLevel(heading, Automation::Peers::AutomationHeadingLevel::Level2);
                    PageRows().Children().Append(heading);
                }
                std::wstring name = PageRowName(*f);
                // Two that read the same: the id too.
                if (std::any_of(page.files.begin(), page.files.end(), [&](DownloadFile const* o) { return o != f && !SameRow(*o, *f) && o->group == f->group && PageRowName(*o) == name; }))
                    name += L" (" + std::wstring(to_hstring(f->id)) + L")";
                wchar_t const state = stateOf(*f);
                uint64_t bytes = 0;
                for (DownloadFile const* o : RowFiles(*f)) bytes += o->bytes;
                hstring const right = state == L'i'   ? Str(L"PageInstalled")
                                      : state == L'd' ? Str(L"PageComing")
                                      : state == L's' ? StrF(L"PageEarlier", {FormatBytes(bytes)})
                                                      : hstring(FormatBytes(bytes));
                Grid row;
                row.ColumnSpacing(12);
                ColumnDefinition c0, c1;
                c0.Width(GridLengthHelper::FromValueAndType(1, GridUnitType::Star));
                c1.Width(GridLengthHelper::Auto());
                row.ColumnDefinitions().Append(c0);
                row.ColumnDefinitions().Append(c1);
                TextBlock left, size;
                left.Text(name);
                left.TextTrimming(TextTrimming::CharacterEllipsis);
                size.Text(right);
                size.Style(NamedStyle(L"SecondaryTextStyle"));
                Grid::SetColumn(size, 1);
                row.Children().Append(left);
                row.Children().Append(size);
                CheckBox box;
                box.Content(row);
                box.HorizontalAlignment(HorizontalAlignment::Stretch);
                box.HorizontalContentAlignment(HorizontalAlignment::Stretch);
                int const key = DownloadKey(*f);
                bool const offered = state == L'-' || state == L's';
                if (state == L's') m_pageEarlier.insert(key);
                if (!offered) m_pageMarks.erase(key);
                box.IsEnabled(offered);
                box.IsChecked(!offered || m_pageMarks.count(key) > 0);
                Automation::AutomationProperties::SetName(box, hstring(name + L", " + std::wstring(right)));
                if (std::wstring const note = DownloadNoteText(*f); !note.empty()) ToolTipService::SetToolTip(box, box_value(note));
                if (offered)
                {
                    auto mark = [this, key](bool on) {
                        if (on) m_pageMarks.insert(key);
                        else m_pageMarks.erase(key);
                        UpdatePageChoice();
                    };
                    box.Checked([mark](auto const&, auto const&) { mark(true); });
                    box.Unchecked([mark](auto const&, auto const&) { mark(false); });
                    m_pageBoxes.emplace(key, box);
                }
                PageRows().Children().Append(box);
            }
        }
        PageScroll().Visibility(page.files.empty() ? Visibility::Collapsed : Visibility::Visible);
        PageRing().IsActive(reading);
        PageRing().Visibility(reading ? Visibility::Visible : Visibility::Collapsed);
        hstring noSelection; // with the line on a newer version, which may be what a selection model there needs
        if (m_selectionAsked && std::none_of(page.files.begin(), page.files.end(), [](DownloadFile const* f) { return f->group == PageGroup::Selection; }))
            noSelection = Str(L"PageNoSelection") + (page.newer > 0 ? L" " + Str(L"PageNewer") : hstring());
        hstring const note = reading                          ? Str(L"PageReading")
                             : page.state == PageState::Failed ? StrF(L"PageFailed", {page.error})
                             : page.state == PageState::Unread ? hstring()
                             : !noSelection.empty()            ? noSelection
                             : page.newer > 0                  ? Str(L"PageNewer")
                             : page.files.empty()              ? Str(L"PageEmpty")
                                                               : hstring();
        bool const said = PageNote().Text() == note;
        PageNote().Text(note);
        PageStatus().Visibility(note.empty() ? Visibility::Collapsed : Visibility::Visible);
        if (!said) Announce(PageNote(), note);
        PageReload().IsEnabled(!reading);
        PageReload().Content(box_value(Str(page.state == PageState::Failed ? L"PageRetry" : L"PageRefresh")));
        UpdatePageChoice();

        // Opened for one group: that group at the top, its first box focused, once the rows have their places.
        if (m_wanted && !reading && !page.files.empty() && PageFlyout().IsOpen())
        {
            PageGroup const wanted = *std::exchange(m_wanted, std::nullopt);
            DispatcherQueue().TryEnqueue(Microsoft::UI::Dispatching::DispatcherQueuePriority::Low, [weak = get_weak(), wanted] {
                auto self = weak.get();
                if (!self) return;
                bool in = false;
                for (auto const& child : self->PageRows().Children())
                {
                    if (auto heading = child.try_as<TextBlock>())
                    {
                        in = unbox_value_or<int32_t>(heading.Tag(), 0) == static_cast<int32_t>(wanted);
                        if (in) self->PageScroll().ChangeView(nullptr, heading.ActualOffset().y, nullptr, true);
                    }
                    else if (auto box = child.try_as<CheckBox>(); in && box && box.IsEnabled())
                    {
                        box.Focus(FocusState::Programmatic);
                        return;
                    }
                }
            });
        }
    }

    // The line at the bottom: how many are marked, their size, and what comes with them.
    void SettingsDialog::UpdatePageChoice()
    {
        if (!m_host) return;
        uint64_t bytes = 0;
        std::vector<DownloadFile const*> needs; // a model, and what that model needs in turn
        for (int key : m_pageMarks)
        {
            for (DownloadFile const* f : RowFiles(DownloadAt(key)))
            {
                bytes += f->bytes;
                for (auto n = m_host->Needed(*f); n && std::find(needs.begin(), needs.end(), n) == needs.end(); n = m_host->Needed(*n)) needs.push_back(n);
            }
        }
        std::wstring text = m_pageMarks.empty() ? std::wstring() : std::wstring(StrF(L"PageMarked", {std::to_wstring(m_pageMarks.size()), FormatBytes(bytes)}));
        for (DownloadFile const* need : needs) text += L" " + std::wstring(StrF(L"DownloadNoteNeeds", {DownloadName(*need), FormatBytes(need->bytes)}));
        PageChoice().Text(text);
        PageAll().IsEnabled(std::any_of(m_pageBoxes.begin(), m_pageBoxes.end(), [this](auto const& b) { return !m_pageMarks.count(b.first) && !m_pageEarlier.count(b.first); }));
        PageDownload().IsEnabled(!m_pageMarks.empty());
    }

    void SettingsDialog::OnPageOpening(IInspectable const&, IInspectable const&)
    {
        if (!m_host) return;
        // Once in a session, and again after a failure; Refresh reads it anew.
        if (PageState const state = m_host->Page().state; state == PageState::Unread || state == PageState::Failed) m_host->ReadPage();
        RefreshPage();
    }

    void SettingsDialog::OnPageAllClick(IInspectable const&, RoutedEventArgs const&)
    {
        for (auto const& [key, box] : m_pageBoxes)
            if (!m_pageEarlier.count(key)) box.IsChecked(true); // an earlier version only when marked by hand
    }

    void SettingsDialog::OnPageReloadClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) m_host->ReadPage();
    }

    // All marked files, one after the other; their progress is in the dialog under the list.
    void SettingsDialog::OnPageDownloadClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (!m_host) return;
        std::vector<DownloadFile const*> files;
        for (DownloadFile const* f : m_host->Page().files) // in the list's order
            if (m_pageMarks.count(DownloadKey(*f)))
                for (DownloadFile const* o : RowFiles(*f)) files.push_back(o);
        m_pageMarks.clear();
        PageFlyout().Hide();
        for (DownloadFile const* f : files) m_host->StartDownload(*f);
    }

    // Opens the adapters' list at the group asked for. The dialog says it is open before its content is laid out, and a
    // flyout can only be shown beside a button that is on the screen: until it is, this looks again, for 5 s at most.
    void SettingsDialog::OpenPageList()
    {
        m_openTimer = DispatcherQueue().CreateTimer();
        m_openTimer.Interval(std::chrono::milliseconds(50));
        m_openTimer.Tick([weak = get_weak(), left = 100](auto const& timer, auto const&) mutable {
            auto self = weak.get();
            if (!self || !self->m_host || !self->m_wanted || --left < 0) return timer.Stop();
            if (!self->PageButton().IsLoaded() || !self->PageButton().XamlRoot() || self->PageButton().ActualWidth() <= 0) return;
            try
            {
                self->PageFlyout().ShowAt(self->PageButton());
            }
            catch (hresult_error const&)
            {
                return; // still not ready
            }
            timer.Stop();
            self->RefreshPage();
        });
        m_openTimer.Start();
    }

    void SettingsDialog::ShowDownloads(std::optional<PageGroup> wanted)
    {
        m_wanted = wanted;
        m_selectionAsked = wanted == PageGroup::Selection;
        SectionBar().SelectedItem(ModelsSectionItem());
        Opened([weak = get_weak()](auto const&, auto const&) {
            auto self = weak.get();
            if (!self) return;
            if (self->m_wanted) self->OpenPageList();
            else if (self->DownloadCombo().IsEnabled()) self->DownloadCombo().Focus(FocusState::Programmatic);
            else self->ModelList().Focus(FocusState::Programmatic);
        });
    }

    // The downloads under way, one line each as under the main window's model box; then the choice, which leaves out
    // the files these lines show.
    void SettingsDialog::UpdateDownloadRows()
    {
        std::map<int, Downloader::Status> shown;
        if (m_host)
            for (auto const& st : m_host->Downloads())
                if (st.state != Downloader::State::Done) shown.emplace(st.key, st);
        for (auto it = m_progressRows.begin(); it != m_progressRows.end();)
        {
            if (shown.count(it->first))
            {
                ++it;
                continue;
            }
            uint32_t index = 0;
            if (DownloadRows().Children().IndexOf(it->second.panel, index)) DownloadRows().Children().RemoveAt(index);
            it = m_progressRows.erase(it);
        }
        for (auto const& [key, st] : shown)
        {
            auto found = m_progressRows.find(key);
            if (found == m_progressRows.end())
            {
                DownloadFile const& f = DownloadAt(key);
                ProgressRow r;
                r.panel = Grid();
                r.panel.ColumnSpacing(8);
                for (auto width : {GridLengthHelper::FromValueAndType(1, GridUnitType::Star), GridLengthHelper::FromPixels(140), GridLengthHelper::Auto(),
                                   GridLengthHelper::Auto()})
                {
                    ColumnDefinition c;
                    c.Width(width);
                    r.panel.ColumnDefinitions().Append(c);
                }
                r.status = TextBlock();
                r.status.Style(NamedStyle(L"CaptionTextBlockStyle"));
                r.status.TextTrimming(TextTrimming::CharacterEllipsis);
                r.status.VerticalAlignment(VerticalAlignment::Center);
                r.bar = ProgressBar();
                r.bar.Maximum(1);
                r.bar.VerticalAlignment(VerticalAlignment::Center);
                Grid::SetColumn(r.bar, 1);
                r.pause = Button();
                Grid::SetColumn(r.pause, 2);
                r.pause.Click([this, &f](auto const&, auto const&) {
                    if (!m_host) return;
                    auto now = m_host->DownloadState(f);
                    if (now && (now->state == Downloader::State::Paused || now->state == Downloader::State::Failed)) m_host->StartDownload(f);
                    else m_host->PauseDownload(f);
                });
                r.cancel = Button();
                r.cancel.Content(box_value(Str(L"DownloadCancel")));
                Grid::SetColumn(r.cancel, 3);
                r.cancel.Click([this, &f](auto const&, auto const&) {
                    if (m_host) m_host->CancelDownload(f);
                });
                r.panel.Children().Append(r.status);
                r.panel.Children().Append(r.bar);
                r.panel.Children().Append(r.pause);
                r.panel.Children().Append(r.cancel);
                Automation::AutomationProperties::SetName(r.panel, hstring(DownloadName(f)));
                Automation::AutomationProperties::SetName(r.bar, hstring(DownloadName(f)));
                Automation::AutomationProperties::SetName(r.cancel, hstring(std::wstring(Str(L"DownloadCancel")) + L": " + DownloadName(f)));
                DownloadRows().Children().Append(r.panel);
                found = m_progressRows.emplace(key, r).first;
            }
            ProgressRow& r = found->second;
            bool const active = st.state != Downloader::State::Paused && st.state != Downloader::State::Failed;
            // A failure says why here: the window's own message is behind this dialog.
            bool const failed = st.state == Downloader::State::Failed;
            hstring const text(failed ? DownloadFailureText(st) : DownloadStatusText(st));
            r.status.TextWrapping(failed ? TextWrapping::Wrap : TextWrapping::NoWrap);
            r.status.Text(text);
            ToolTipService::SetToolTip(r.status, box_value(text));
            r.bar.IsIndeterminate(st.state == Downloader::State::Queued || st.state == Downloader::State::Connecting);
            r.bar.Value(st.total ? double(st.done) / double(st.total) : 0.0);
            r.bar.ShowPaused(st.state == Downloader::State::Paused);
            r.bar.ShowError(st.state == Downloader::State::Failed);
            // A lost connection is resumed, as its text says.
            hstring const pause = Str(active ? L"DownloadPause" : failed && st.failure != Downloader::Failure::Network ? L"DownloadRetry" : L"DownloadResume");
            r.pause.Content(box_value(pause));
            Automation::AutomationProperties::SetName(r.pause, hstring(std::wstring(pause) + L": " + DownloadName(DownloadAt(st.key))));
        }
        DownloadRows().Visibility(m_progressRows.empty() ? Visibility::Collapsed : Visibility::Visible);
        RefreshDownloadChoice();
        RefreshPage();
    }

    Windows::Foundation::IAsyncAction SettingsDialog::OnBrowseModelsFolder(IInspectable const&, RoutedEventArgs const&)
    {
        auto strong = get_strong();
        std::wstring folder = PickFolder(OwnerWindow(), std::wstring(Str(L"PickModelsFolderTitle")), Ctx().ModelsFolder());
        if (!folder.empty() && m_host) m_host->ChangeModelsFolder(folder);
        co_return;
    }

    void SettingsDialog::OnResetModelsFolder(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) m_host->ChangeModelsFolder(L"");
    }

    Windows::Foundation::IAsyncAction SettingsDialog::OnBrowseVaeFolder(IInspectable const&, RoutedEventArgs const&)
    {
        auto strong = get_strong();
        std::wstring start = std::wstring(VaeFolderBox().Text());
        if (start.empty()) start = Ctx().ModelsFolder();
        std::wstring folder = PickFolder(OwnerWindow(), std::wstring(Str(L"PickVaeFolderTitle")), start);
        if (!folder.empty() && m_host) m_host->ChangeVaeFolder(folder);
        co_return;
    }

    // Back to the automatic search (UI design 7): the models folder, then a "vae" folder up to three levels above.
    void SettingsDialog::OnAutoVaeFolder(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) m_host->ChangeVaeFolder(L"");
    }

    void SettingsDialog::OnRescan(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) m_host->RescanModelsNow();
    }

    // ---- output ------------------------------------------------------------------------------------------------

    void SettingsDialog::UpdateOutputUi()
    {
        auto const& s = Ctx().settings;
        bool folder = s.outputLocation == OutputLocation::Folder;
        bool const tree = s.outputLocation == OutputLocation::TreeCopy;
        OutputFolderBox().IsEnabled(folder);
        OutputFolderBrowse().IsEnabled(folder);
        OutputFolderBox().PlaceholderText(folder ? Str(L"OutputFolderNone") : hstring()); // OutputStemFor
        // Where the copy of a folder tree goes: only with that choice. Empty means beside the source folder.
        TreeCopyFolderGrid().Visibility(tree ? Visibility::Visible : Visibility::Collapsed);
        TreeCopyFolderBeside().IsEnabled(!s.treeCopyFolder.empty());
        if (tree)
            SuffixExample().Text(s.treeCopyFolder.empty()
                                     ? StrF(L"TreeCopyExampleBeside", {s.suffix, OutputExtension(s.outputFormat)})
                                     : StrF(L"TreeCopyExampleFolder", {s.suffix, OutputExtension(s.outputFormat), s.treeCopyFolder}));
        else SuffixExample().Text(StrF(L"SuffixExample", {s.suffix, OutputExtension(s.outputFormat)}));
        // The quality box only for JPEG; a note on what each format keeps.
        JpegQualityBox().Visibility(s.outputFormat == OutputFormat::Jpeg ? Visibility::Visible : Visibility::Collapsed);
        FormatNote().Text(Str(s.outputFormat == OutputFormat::Jpeg   ? L"FormatNoteJpeg"
                              : s.outputFormat == OutputFormat::Webp ? L"FormatNoteWebp"
                                                                     : L"FormatNotePng"));
    }

    void SettingsDialog::OnOutputLocationChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        int32_t const i = OutputLocationRadios().SelectedIndex();
        Ctx().settings.outputLocation = i == 1 ? OutputLocation::Folder : i == 2 ? OutputLocation::TreeCopy : OutputLocation::BesideImage;
        UpdateOutputUi();
    }

    void SettingsDialog::OnSuffixChanged(IInspectable const&, TextChangedEventArgs const&)
    {
        if (m_loading) return;
        Settings tmp;
        tmp.suffix = std::wstring(SuffixBox().Text());
        tmp.Normalize(); // the same cleaning as on load: no separators, no leading underscore
        Ctx().settings.suffix = tmp.suffix;
        UpdateOutputUi();
    }

    void SettingsDialog::OnFormatChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        int32_t const i = FormatCombo().SelectedIndex();
        if (i < 0 || i > 2) return;
        Ctx().settings.outputFormat = static_cast<OutputFormat>(i);
        UpdateOutputUi();
    }

    // Typed quality: clamped to 1..100 by the box; text that is not a number puts the value back.
    void SettingsDialog::OnJpegQualityChanged(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        double const v = e.NewValue();
        if (!std::isfinite(v))
        {
            box.Value(Ctx().settings.jpegQuality);
            return;
        }
        Ctx().settings.jpegQuality = std::clamp(static_cast<int32_t>(std::lround(v)), 1, 100);
        if (v != Ctx().settings.jpegQuality) box.Value(Ctx().settings.jpegQuality); // a typed fraction: what counts is shown
    }

    Windows::Foundation::IAsyncAction SettingsDialog::OnBrowseOutputFolder(IInspectable const&, RoutedEventArgs const&)
    {
        auto strong = get_strong();
        std::wstring folder = PickFolder(OwnerWindow(), std::wstring(Str(L"PickOutputFolderTitle")), Ctx().settings.outputFolder);
        if (!folder.empty())
        {
            Ctx().settings.outputFolder = folder;
            OutputFolderBox().Text(folder);
        }
        co_return;
    }

    Windows::Foundation::IAsyncAction SettingsDialog::OnBrowseTreeCopyFolder(IInspectable const&, RoutedEventArgs const&)
    {
        auto strong = get_strong();
        std::wstring folder = PickFolder(OwnerWindow(), std::wstring(Str(L"PickTreeCopyFolderTitle")), Ctx().settings.treeCopyFolder);
        if (!folder.empty())
        {
            Ctx().settings.treeCopyFolder = folder;
            TreeCopyFolderBox().Text(folder);
            UpdateOutputUi();
        }
        co_return;
    }

    void SettingsDialog::OnTreeCopyBesideClick(IInspectable const&, RoutedEventArgs const&)
    {
        Ctx().settings.treeCopyFolder.clear();
        TreeCopyFolderBox().Text(L"");
        UpdateOutputUi();
    }

    void SettingsDialog::OnGreyToggled(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        Ctx().settings.saveGreyAsGreyscale = GreySwitch().IsOn();
    }

    // ---- video -------------------------------------------------------------------------------------------------

    // The controls from the settings and the encoders that started: H.265 and 10-bit only where the NVIDIA encoder makes
    // them, the Windows encoder not with H.265, an encoder chosen earlier that did not start shown as Automatic (the
    // setting itself is kept, so it applies again on a computer where it starts), and a line saying what a job gets.
    void SettingsDialog::UpdateVideoUi()
    {
        bool const was = m_loading;
        m_loading = true;
        auto& v = Ctx().settings.video;
        EncoderSupport const& enc = Ctx().videoEncoders;
        bool const h265 = v.codec == VideoCodec::H265;
        VideoCodecH265Item().IsEnabled(CanOfferH265(enc));
        VideoCodecCombo().SelectedIndex(h265 ? 1 : 0);
        VideoBitDepth10Item().IsEnabled(CanOfferTenBit(enc));
        VideoBitDepthCombo().SelectedIndex(EffectiveBitDepth(v) == 10 ? 1 : 0);
        VideoBitDepthCombo().IsEnabled(h265 && CanOfferTenBit(enc));
        VideoCodecNote().Text(Str(!CanOfferH265(enc) ? L"VideoCodecNoteNoH265"
                                  : !h265        ? L"VideoCodecNoteH264"
                                  : CanOfferTenBit(enc) ? L"VideoCodecNoteH265"
                                                        : L"VideoCodecNoteNoTenBit"));
        VideoFormatNote().Text(Str(v.container == VideoContainer::Mp4   ? L"VideoFormatNoteMp4"
                                   : v.container == VideoContainer::Mkv ? L"VideoFormatNoteMkv"
                                                                        : L"VideoFormatNoteAuto"));

        auto encoderName = [](VideoEncoder e) {
            return Str(e == VideoEncoder::Nvidia ? L"VideoEncoderNvidia" : e == VideoEncoder::Windows ? L"VideoEncoderWindows" : L"VideoEncoderAuto");
        };
        // The list is made once: the encoders are probed at start, and replacing a combo box's items inside its own
        // selection change brings WinUI down. Later updates only enable, disable and select.
        if (m_videoEncoders.empty())
        {
            m_videoEncoders = {VideoEncoder::Automatic};
            for (VideoEncoder e : ListedEncoders(enc)) m_videoEncoders.push_back(e);
            for (VideoEncoder e : m_videoEncoders)
            {
                ComboBoxItem item;
                item.Content(box_value(encoderName(e)));
                VideoEncoderCombo().Items().Append(item);
            }
        }
        int32_t selected = 0;
        for (size_t i = 0; i < m_videoEncoders.size(); ++i)
        {
            // An encoder that cannot make the codec at all (Windows with H.265) is listed but cannot be chosen.
            VideoEncoderCombo().Items().GetAt(static_cast<uint32_t>(i)).as<ComboBoxItem>().IsEnabled(
                m_videoEncoders[i] == VideoEncoder::Automatic || EncoderCan(enc, m_videoEncoders[i], v.codec, 8));
            if (m_videoEncoders[i] == v.encoder) selected = static_cast<int32_t>(i);
        }
        VideoEncoderCombo().SelectedIndex(selected);

        // What a job gets now, with a source MP4 can hold.
        ResolvedVideo const r = ResolveVideo(v, enc, {});
        std::wstring note;
        if (!r.ok) note = Str(L"VideoEncoderNoteNone");
        else
        {
            if (v.encoder != VideoEncoder::Automatic && selected == 0)
                note = std::wstring(StrF(L"VideoEncoderNoteMissing", {std::wstring(encoderName(v.encoder))})) + L" ";
            else if (v.encoder == VideoEncoder::Automatic) note = std::wstring(Str(L"VideoEncoderNoteAuto")) + L" ";
            if (h265 && enc.windowsH264) note += std::wstring(Str(L"VideoEncoderNoteWindowsH265")) + L" ";
            std::wstring const codec = r.codec == VideoCodec::H265 ? std::wstring(StrF(L"VideoCodecNameH265", {std::to_wstring(r.bitDepth)}))
                                                                   : std::wstring(Str(L"VideoCodecNameH264"));
            note += StrF(L"VideoWrittenAs", {codec, std::wstring(encoderName(r.encoder))});
            if (r.encoder == VideoEncoder::Windows) note += L" " + std::wstring(Str(L"VideoEncoderNoteWindowsSize"));
        }
        VideoEncoderNote().Text(note);
        m_loading = was;
    }

    void SettingsDialog::OnVideoChanged(IInspectable const& sender, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        auto& v = Ctx().settings.video;
        auto combo = sender.as<ComboBox>();
        int32_t const i = combo.SelectedIndex();
        if (i < 0) return;
        if (combo == VideoCodecCombo())
        {
            v.codec = i == 1 ? VideoCodec::H265 : VideoCodec::H264;
            // H.265 needs the NVIDIA encoder: a chosen Windows encoder goes back to Automatic (as Settings::Normalize does).
            if (v.codec == VideoCodec::H265 && v.encoder == VideoEncoder::Windows) v.encoder = VideoEncoder::Automatic;
        }
        else if (combo == VideoBitDepthCombo())
        {
            // Only enabled with H.265, where it is the stored choice.
            if (v.codec == VideoCodec::H265) v.h265BitDepth = i == 1 ? 10 : 8;
        }
        else if (combo == VideoFormatCombo() && i <= 2) v.container = static_cast<VideoContainer>(i);
        else if (combo == VideoEncoderCombo() && static_cast<size_t>(i) < m_videoEncoders.size()) v.encoder = m_videoEncoders[i];
        // The rebuild of the encoder list happens after this event, not inside it.
        DispatcherQueue().TryEnqueue([weak = get_weak()] {
            if (auto self = weak.get()) self->UpdateVideoUi();
        });
    }

    void SettingsDialog::OnAfterInterruptedChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        Ctx().settings.video.afterInterrupted = AfterInterruptedRadios().SelectedIndex() == 1 ? AfterInterrupted::Leave : AfterInterrupted::Ask;
    }

    // Explorer's Send to menu (SendTo.h): the shortcut is made or removed at once; when that fails the switch goes back
    // and the note says why.
    void SettingsDialog::OnSendToToggled(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        bool const on = SendToSwitch().IsOn();
        std::wstring error;
        if (SetSendTo(on, Ctx().launcherPath, error))
        {
            SendToNote().Text(Str(L"SendToNote/Text"));
            return;
        }
        m_loading = true;
        SendToSwitch().IsOn(!on);
        m_loading = false;
        SendToNote().Text(StrF(L"SendToFailed", {error}));
    }

    // The crash log (CrashLog.h), beside the program only. Turned on, it starts at once; when that folder cannot be
    // written the switch goes back off and the note says why. Turned off, it stops at once; SRUpscale.log stays.
    void SettingsDialog::OnCrashLogToggled(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        auto& ctx = Ctx();
        if (!CrashLogSwitch().IsOn())
        {
            StopCrashLog();
            ctx.settings.crashLog = false;
            CrashLogNote().Text(Str(L"CrashLogNote/Text"));
            return;
        }
        if (unsigned long const error = StartCrashLog(ctx.homeDir, kAppVersion); error != 0)
        {
            m_loading = true;
            CrashLogSwitch().IsOn(false);
            m_loading = false;
            ctx.settings.crashLog = false;
            ctx.crashLogRefused.clear(); // left off by hand, for good
            CrashLogNote().Text(StrF(L"CrashLogFailed", {CrashLogFolderText(ctx.homeDir), SystemErrorText(error)}));
            return;
        }
        ctx.settings.crashLog = true;
        ctx.crashLogRefused.clear();
        CrashLogNote().Text(Str(L"CrashLogNote/Text"));
    }

    // ---- advanced: training buckets ------------------------------------------------------------------------------

    // The minimum tier: the ladder from the resolution down, the stored value kept when it is on it, else the lowest.
    void SettingsDialog::UpdateMinimumTiers()
    {
        bool const was = m_loading;
        m_loading = true;
        auto& b = Ctx().settings.options.buckets;
        MinimumTierCombo().Items().Clear();
        int32_t selected = -1, count = 0;
        for (int32_t tier : kTiers)
        {
            if (tier > b.resolution) continue;
            if (tier == b.minimumTier) selected = count;
            MinimumTierCombo().Items().Append(box_value(StrF(L"TierItem", {std::to_wstring(tier)})));
            ++count;
        }
        if (selected < 0)
        {
            selected = count - 1;
            b.minimumTier = kTiers[kTierCount - 1];
        }
        MinimumTierCombo().SelectedIndex(selected);
        m_loading = was;
    }

    // The main window makes new jobs when the dialog closes (OnJobOptionsChanged): the tiles change with this.
    void SettingsDialog::OnTilingChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        if (auto const item = TilingCombo().SelectedItem().try_as<ComboBoxItem>())
            ParseTiling(to_string(unbox_value<hstring>(item.Tag())), Ctx().settings.tiling);
        Ctx().settings.overlap = std::max(Ctx().settings.overlap, MinOverlap(Ctx().settings.tiling));
        m_loading = true;
        ShowOverlap();
        m_loading = false;
    }

    // The overlap and its range, which the tile plan sets.
    void SettingsDialog::ShowOverlap()
    {
        double const least = MinOverlap(Ctx().settings.tiling);
        OverlapSlider().Minimum(least);
        OverlapValueBox().Minimum(least);
        OverlapSlider().Value(Ctx().settings.overlap);
        OverlapValueBox().Value(Ctx().settings.overlap);
    }

    // The main window loads the model again with it when the dialog closes (RefreshModelList, LoadSelectedModel).
    void SettingsDialog::OnVaePrecisionChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        Ctx().settings.vaePrecision = VaePrecisionCombo().SelectedIndex() == 1 ? VaePrecision::Bf16 : VaePrecision::Fp16;
    }

    void SettingsDialog::OnBucketsChanged(IInspectable const& sender, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        auto& b = Ctx().settings.options.buckets;
        auto combo = sender.as<ComboBox>();
        int32_t const i = combo.SelectedIndex();
        if (i < 0) return;
        if (combo == TrainerCombo()) b.trainer = i == 1 ? Trainer::Musubi : Trainer::AiToolkit;
        else if (combo == TooSmallCombo()) b.tooSmall = i == 1 ? TooSmall::X4ThenLowerTier : TooSmall::LowerTier;
        else if (combo == FaithfulCombo()) b.faithful = i == 1 ? FaithfulSize::Full : FaithfulSize::Reduced;
        else if (combo == ResolutionCombo() && i < kTierCount)
        {
            b.resolution = kTiers[i];
            UpdateMinimumTiers();
        }
        else if (combo == MinimumTierCombo())
        {
            // The list starts at the resolution.
            int32_t n = 0;
            for (int32_t tier : kTiers)
            {
                if (tier > b.resolution) continue;
                if (n++ == i) b.minimumTier = tier;
            }
        }
    }

    // Detail and grain: 0 "Faster" (the cheap recipe more often) to 2 "More faithful".
    void SettingsDialog::OnDetailSliderChanged(IInspectable const&, Controls::Primitives::RangeBaseValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        Ctx().settings.options.buckets.slider = std::clamp(static_cast<int32_t>(std::lround(e.NewValue())), 0, 2);
    }

    // ---- engine ------------------------------------------------------------------------------------------------

    void SettingsDialog::OnEngineChanged(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        auto& s = Ctx().settings;
        s.flashAttention = FlashAttentionSwitch().IsOn();
        s.int8Attention = Int8AttentionSwitch().IsOn();
        s.int8Fused = Int8FusedSwitch().IsOn();
    }

    // Turned off, the model loads when the dialog closes (RefreshModelList); turned on, one that is loaded stays.
    void SettingsDialog::OnLoadOnDemandToggled(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        Ctx().settings.loadOnDemand = LoadOnDemandSwitch().IsOn();
    }

    void SettingsDialog::OnAskAgainClick(IInspectable const&, RoutedEventArgs const&)
    {
        Ctx().settings.silenced.clear();
        Ctx().Save();
        AskAgainButton().IsEnabled(false);
    }

    void SettingsDialog::ListColors()
    {
        constexpr wchar_t const* kNames[] = {L"AccentWindows", L"AccentRed", L"AccentBlue", L"AccentTeal", L"AccentGray"}; // in the order of Accent
        for (size_t i = 0; i < std::size(kNames); ++i)
        {
            hstring const name = Str(kNames[i]);
            Shapes::Rectangle sample;
            sample.Width(16);
            sample.Height(16);
            sample.RadiusX(3);
            sample.RadiusY(3);
            Media::SolidColorBrush const color(SampleOf(Ctx().settings.look, static_cast<Accent>(i)));
            m_samples.push_back(color);
            sample.Fill(color);
            TextBlock text;
            text.Text(name);
            StackPanel line;
            line.Orientation(Orientation::Horizontal);
            line.Spacing(8);
            line.Children().Append(sample);
            line.Children().Append(text);
            ComboBoxItem item;
            item.Content(line);
            Automation::AutomationProperties::SetName(item, name);
            AccentCombo().Items().Append(item);
        }
        AccentCombo().SelectedIndex(static_cast<int32_t>(Ctx().settings.accent));
    }

    void SettingsDialog::OnLookChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_loading || LookCombo().SelectedIndex() < 0 || AccentCombo().SelectedIndex() < 0) return;
        auto& s = Ctx().settings;
        s.look = static_cast<Look>(LookCombo().SelectedIndex());
        s.accent = static_cast<Accent>(AccentCombo().SelectedIndex());
        m_lookWaits = true;
        ShowLook();
    }

    void SettingsDialog::OnLookListClosed(IInspectable const&, IInspectable const&)
    {
        ShowLook();
    }

    // Not while a list is open, nor from within its events: the list itself would change its colors while it is closing.
    void SettingsDialog::ShowLook()
    {
        DispatcherQueue().TryEnqueue(Microsoft::UI::Dispatching::DispatcherQueuePriority::Low, [self = get_strong()] {
            if (!self->m_lookWaits || !self->m_host || self->LookCombo().IsDropDownOpen() || self->AccentCombo().IsDropDownOpen()) return;
            self->m_lookWaits = false;
            for (size_t i = 0; i < self->m_samples.size(); ++i) // red is another one in Ink
                self->m_samples[i].Color(SampleOf(Ctx().settings.look, static_cast<Accent>(i)));
            bool const shown = self->m_host->LookChanged();
            self->LookLaterText().Visibility(shown ? Visibility::Collapsed : Visibility::Visible);
            if (shown) srup_app::Refresh(*self); // a dialog is not inside the window's own tree
        });
    }

    // The options pane follows when the dialog closes (OpenSettings).
    void SettingsDialog::OnShowFidelityToggled(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        auto& s = Ctx().settings;
        s.showFidelity = ShowFidelitySwitch().IsOn();
        if (!s.showFidelity) s.options.fidelity = 0;
    }

    // The tile pipeline: from the next picture run, and from the next video job (SetVideoTilePipeline).
    void SettingsDialog::OnTilePipelineToggled(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        Ctx().settings.tilePipeline = TilePipelineSwitch().IsOn();
        SetVideoTilePipeline(Ctx().settings.tilePipeline);
    }

    // TAEF1 instead of the VAE: downloaded the first time the switch is turned on; the model loads again with it once
    // the dialog closes (the window's rescan) or the download has finished.
    void SettingsDialog::OnFastVaeToggled(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        Ctx().settings.fastVae = FastVaeSwitch().IsOn();
        if (!m_host) return;
        if (DownloadFile const* f = FindDownload("taef1"); f && Ctx().settings.fastVae && !m_host->Installed(*f) && !m_host->DownloadState(*f))
            m_host->StartDownload(*f);
        RefreshModels(); // the TAEF1 row of the list, with the download's progress
    }

    void SettingsDialog::OnOverlapChanged(IInspectable const&, Primitives::RangeBaseValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        Ctx().settings.overlap = SnapToStep(e.NewValue(), MinOverlap(Ctx().settings.tiling), 0.75, 0.05);
        m_loading = true;
        OverlapValueBox().Value(Ctx().settings.overlap);
        m_loading = false;
    }

    // Typed overlap: clamped by the box, snapped to the slider's step; text that is not a number puts the value back.
    void SettingsDialog::OnOverlapBoxChanged(NumberBox const&, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        double const v = e.NewValue();
        if (std::isfinite(v)) Ctx().settings.overlap = SnapToStep(v, MinOverlap(Ctx().settings.tiling), 0.75, 0.05);
        DispatcherQueue().TryEnqueue([weak = get_weak()] {
            auto self = weak.get();
            if (!self) return;
            self->m_loading = true;
            self->ShowOverlap();
            self->m_loading = false;
        });
    }

    // An automatic one has an empty box that says so; a number typed there takes over, and an emptied box is automatic again.
    void SettingsDialog::ShowMaskEdge()
    {
        bool const before = std::exchange(m_loading, true);
        auto const show = [](NumberBox const& box, CheckBox const& automatic, int32_t value) {
            automatic.IsChecked(value < 0);
            box.Value(value < 0 ? std::numeric_limits<double>::quiet_NaN() : value);
        };
        show(MaskExpansionBox(), MaskExpansionAuto(), Ctx().settings.maskExpansion);
        show(MaskFeatheringBox(), MaskFeatheringAuto(), Ctx().settings.maskFeathering);
        m_loading = before;
    }

    void SettingsDialog::OnMaskEdgeAuto(IInspectable const& sender, RoutedEventArgs const&)
    {
        auto const box = sender.as<CheckBox>();
        int32_t& value = box == MaskExpansionAuto() ? Ctx().settings.maskExpansion : Ctx().settings.maskFeathering;
        value = unbox_value_or<bool>(box.IsChecked(), true) ? -1 : 5;
        ShowMaskEdge();
    }

    void SettingsDialog::OnMaskEdgeChanged(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        int32_t& value = box == MaskExpansionBox() ? Ctx().settings.maskExpansion : Ctx().settings.maskFeathering;
        value = std::isfinite(e.NewValue()) ? std::clamp(static_cast<int32_t>(std::lround(e.NewValue())), 0, 100) : -1;
        ShowMaskEdge();
    }

    void SettingsDialog::OnRecolorStrengthChanged(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        double const v = e.NewValue();
        if (!std::isfinite(v))
        {
            box.Value(Ctx().settings.options.recolorStrength);
            return;
        }
        Ctx().settings.options.recolorStrength = std::clamp(static_cast<int32_t>(std::lround(v)), 0, 100);
        if (v != Ctx().settings.options.recolorStrength) box.Value(Ctx().settings.options.recolorStrength);
    }

    void SettingsDialog::OnVersionsChanged(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        double v = e.NewValue();
        if (!std::isfinite(v))
        {
            box.Value(Ctx().settings.earlierVersions);
            return;
        }
        Ctx().settings.earlierVersions = std::clamp(static_cast<int32_t>(std::lround(v)), 0, 20);
        if (v != Ctx().settings.earlierVersions) box.Value(Ctx().settings.earlierVersions);
    }

    // ---- rented GPU ----------------------------------------------------------------------------------------------

    namespace
    {
        void WipeKey(std::string& key)
        {
            SecureZeroMemory(key.data(), key.size());
            key.clear();
        }

        // The key test's trouble in the words a run has for the same one.
        RunError KeyTestError(VastError::Kind kind)
        {
            switch (kind)
            {
            case VastError::Kind::Cancelled: return RunError::Cancelled;
            case VastError::Kind::BadRequest: return RunError::BadRequest;
            case VastError::Kind::Network: return RunError::Network;
            case VastError::Kind::Busy: return RunError::Busy;
            case VastError::Kind::KeyRejected: return RunError::KeyRejected;
            case VastError::Kind::NoCredit: return RunError::NoCredit;
            case VastError::Kind::NotFound: return RunError::NotFound;
            case VastError::Kind::Rejected: return RunError::VastRejected;
            case VastError::Kind::Server: return RunError::VastServer;
            case VastError::Kind::BadReply: return RunError::VastBadReply;
            default: return RunError::Internal; // the test reads the account only: no other kind comes of it
            }
        }
    }

    void SettingsDialog::SetRemoteRun(bool on)
    {
        m_remoteRun = on;
        UpdateRemoteKeyUi();
    }

    // What may be done with the key now. Without it a rented machine cannot be destroyed, nor with a key of another account, which
    // does not show the machine: its note stays, and nothing new is rented until the earlier key is back or the user says that it
    // is gone (MainWindow::AskToForget). So a run keeps the key as it is, and while a rental is noted it cannot be removed, and a
    // new one is saved only on a second click.
    bool SettingsDialog::UpdateRemoteKeyUi()
    {
        RemoteMode const mode = RemoteBackend();
        bool const real = mode == RemoteMode::Real; // else the stored key is left alone
        bool const rentals = RemoteJournalHasRentals();
        RemoteKeyBox().IsEnabled(real);
        RemoteKeyBox().PlaceholderText(Str(mode == RemoteMode::Test          ? L"RemoteTestKey"
                                           : RemoteKey() == VastKeyState::Found ? L"RemoteKeySaved"
                                                                                : L"RemoteKeyNone"));
        RemoteKeySaveButton().IsEnabled(real && !m_remoteRun);
        RemoteKeyTestButton().IsEnabled(mode != RemoteMode::Refused && !m_testStop);
        RemoteKeyRemoveButton().IsEnabled(real && !m_remoteRun && !rentals);
        wchar_t const* const warning = mode == RemoteMode::Refused ? L"RemoteBackendUnknown"
                                       : m_remoteRun               ? L"RemoteKeyInUse"
                                       : rentals                   ? L"RemoteKeySameAccount"
                                                                   : nullptr;
        RemoteKeyWarning().Text(warning ? Str(warning) : hstring());
        RemoteKeyWarning().Visibility(warning ? Visibility::Visible : Visibility::Collapsed);
        return rentals;
    }

    // The line about the key; vast.ai's or the system's own words only in its tooltip, after the line.
    void SettingsDialog::ShowKeyResult(hstring const& text, hstring const& details)
    {
        RemoteKeyResult().Text(text);
        RemoteKeyResult().Visibility(text.empty() ? Visibility::Collapsed : Visibility::Visible);
        Announce(RemoteKeyResult(), text);
        ToolTipService::SetToolTip(RemoteKeyResult(), details.empty() ? IInspectable{nullptr} : box_value(std::wstring(text) + L"\n" + std::wstring(details)));
    }

    void SettingsDialog::StopKeyTest()
    {
        if (!m_testStop) return;
        *m_testStop = true;
        m_testStop = nullptr;
        RemoteKeyTestButton().IsEnabled(true);
    }

    // Enter in the box saves, but does not agree to "Save anyway": that takes the button.
    void SettingsDialog::OnRemoteKeyDown(IInspectable const&, Input::KeyRoutedEventArgs const& e)
    {
        if (e.Key() != Windows::System::VirtualKey::Enter) return;
        e.Handled(true);
        if (e.KeyStatus().WasKeyDown || !RemoteKeySaveButton().IsEnabled()) return;
        if (m_saveArmed) Announce(RemoteKeySaveButton(), Str(L"RemoteKeySameAccount")); // no focus there: Enter held down would press it
        else OnRemoteKeySave(nullptr, nullptr);
    }

    void SettingsDialog::OnRemoteKeySave(IInspectable const&, RoutedEventArgs const&)
    {
        bool const rentals = UpdateRemoteKeyUi();
        if (RemoteBackend() != RemoteMode::Real || m_remoteRun) return;
        std::string key = to_string(RemoteKeyBox().Password());
        bool const none = key.empty();
        if (!CleanVastKey(key))
        {
            WipeKey(key);
            StopKeyTest();
            ShowKeyResult(Str(none ? L"RemoteKeyEmpty" : L"RemoteKeyWrong"));
            return;
        }
        if (rentals && !m_saveArmed)
        {
            WipeKey(key);
            m_saveArmed = true;
            RemoteKeySaveButton().Content(box_value(Str(L"RemoteKeySaveAnyway")));
            Announce(RemoteKeySaveButton(), Str(L"RemoteKeySameAccount"));
            return;
        }
        uint32_t const error = SaveVastKey(key);
        WipeKey(key);
        StopKeyTest(); // it may be testing the key that was saved before
        if (error)
        {
            ShowKeyResult(error == ERROR_INVALID_PARAMETER ? Str(L"RemoteKeyWrong") : StrF(L"RemoteKeyNotSaved", {SystemErrorText(error)}));
            return;
        }
        m_keyChanged = true;
        m_saveArmed = false;
        RemoteKeySaveButton().Content(box_value(Str(L"RemoteKeySaveButton/Content")));
        RemoteKeyBox().Password(L"");
        ShowKeyResult({});
        UpdateRemoteKeyUi();
    }

    // Tests the key in the box, or with an empty box the saved one.
    void SettingsDialog::OnRemoteKeyTest(IInspectable const&, RoutedEventArgs const&)
    {
        UpdateRemoteKeyUi();
        if (RemoteBackend() == RemoteMode::Refused) return;
        std::string key = to_string(RemoteKeyBox().Password());
        if (key.empty())
        {
            if (VastKeyState const stored = RemoteKey(); stored != VastKeyState::Found)
            {
                ShowKeyResult(Str(stored == VastKeyState::None ? ErrorTextId(RunError::NoKey) : std::wstring_view(L"RemoteKeyUnreadable")));
                return;
            }
        }
        else if (!CleanVastKey(key))
        {
            WipeKey(key);
            ShowKeyResult(Str(L"RemoteKeyWrong"));
            return;
        }
        StopKeyTest();
        m_testStop = std::make_shared<std::atomic<bool>>(false);
        RemoteKeyTestButton().IsEnabled(false);
        ShowKeyResult(Str(L"RemoteKeyTesting"));
        TestKeyAsync(key, m_testStop);
        WipeKey(key);
    }

    // The test blocks for up to a few minutes, so it runs on another thread. `stop` ends it, and a stopped test says nothing.
    fire_and_forget SettingsDialog::TestKeyAsync(std::string key, std::shared_ptr<std::atomic<bool>> stop)
    {
        auto weak = get_weak();
        auto dispatcher = DispatcherQueue();
        bool const typed = !key.empty(); // the one in the box, not the saved one
        co_await resume_background();
        std::optional<RemoteKeyTest> test;
        try
        {
            test = TestRemoteKey(key, VastStop(*stop));
        }
        catch (...)
        {
        }
        WipeKey(key);
        dispatcher.TryEnqueue([weak, stop, test, typed] {
            auto self = weak.get();
            if (!self || *stop) return;
            self->StopKeyTest(); // it is over: the button again
            auto const show = [&self](hstring const& text, hstring const& details = {}) { // the stand-in's answer says nothing of a real key
                self->ShowKeyResult(RemoteBackend() == RemoteMode::Test ? StrF(L"RemoteKeyTestAnswer", {std::wstring(text)}) : text, details);
            };
            // Only Save keeps the key: closing the dialog drops what is in the box.
            auto const works = [&](hstring const& text) {
                show(typed && self->RemoteKeySaveButton().IsEnabled() ? text + L" " + Str(L"RemoteKeyNotSavedYet") : text);
            };
            if (!test) show(Str(ErrorTextId(RunError::Internal)));
            else if (test->error) show(Str(ErrorTextId(KeyTestError(test->error.kind))), to_hstring(test->error.text));
            else if (test->account.canPay == false) works(Str(L"RemoteKeyCannotPay"));
            else if (test->account.credit) works(StrF(L"RemoteKeyWorks", {Money(*test->account.credit)}));
            else works(Str(L"RemoteKeyWorksOnly"));
        });
    }

    void SettingsDialog::OnRemoteKeyRemove(IInspectable const&, RoutedEventArgs const&)
    {
        bool const rentals = UpdateRemoteKeyUi();
        if (RemoteBackend() != RemoteMode::Real || m_remoteRun || rentals) return;
        StopKeyTest();
        if (DeleteVastKey()) ShowKeyResult({});
        else ShowKeyResult(hstring(SystemErrorText(GetLastError())));
        UpdateRemoteKeyUi();
    }

    void SettingsDialog::OnRemotePerHourChanged(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        double const v = e.NewValue();
        if (!std::isfinite(v))
        {
            box.Value(Ctx().settings.remote.maxPerHour);
            return;
        }
        Ctx().settings.remote.maxPerHour = std::clamp(v, 0.05, 10.0); // the range of Settings.cpp
    }

    void SettingsDialog::OnRemotePerRunChanged(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        double const v = e.NewValue();
        if (!std::isfinite(v))
        {
            box.Value(Ctx().settings.remote.maxPerRun);
            return;
        }
        Ctx().settings.remote.maxPerRun = std::clamp(v, 0.1, 100.0); // the range of Settings.cpp
    }

    // The path of the ignored list, and under it how many numbers it holds, read on another thread.
    void SettingsDialog::UpdateRemoteIgnored()
    {
        std::wstring const& file = Ctx().settings.remote.ignoredFile;
        RemoteIgnoredBox().Text(file);
        RemoteIgnoredClear().IsEnabled(!file.empty());
        ++m_ignoredRead;
        ToolTipService::SetToolTip(RemoteIgnoredNote(), IInspectable{nullptr});
        RemoteIgnoredNote().Text(file.empty() ? Str(L"RemoteIgnoredNote/Text") : hstring());
        if (!file.empty()) CountIgnored(LimitsOf(Ctx().settings.remote), m_ignoredRead);
    }

    fire_and_forget SettingsDialog::CountIgnored(VastLimits limits, int read)
    {
        auto weak = get_weak();
        auto dispatcher = DispatcherQueue();
        co_await resume_background();
        std::vector<uint64_t> ids;
        VastError error;
        try
        {
            error = LoadVastIgnored(limits, ids);
        }
        catch (...)
        {
            error.kind = VastError::Kind::IgnoredList;
        }
        dispatcher.TryEnqueue([weak, read, error, count = ids.size()] {
            auto self = weak.get();
            if (!self || read != self->m_ignoredRead) return;
            if (error)
            {
                hstring const text = Str(ErrorTextId(RunError::IgnoredList));
                self->RemoteIgnoredNote().Text(text);
                ToolTipService::SetToolTip(self->RemoteIgnoredNote(), box_value(std::wstring(text) + L"\n" + std::wstring(to_hstring(error.text))));
            }
            else self->RemoteIgnoredNote().Text(StrF(L"RemoteIgnoredCount", {std::to_wstring(count)}));
        });
    }

    Windows::Foundation::IAsyncAction SettingsDialog::OnBrowseRemoteIgnored(IInspectable const&, RoutedEventArgs const&)
    {
        auto strong = get_strong();
        std::wstring const start = fs::path(Ctx().settings.remote.ignoredFile).parent_path().wstring();
        auto const files = PickOpenFiles(OwnerWindow(), std::wstring(Str(L"RemoteIgnoredHeader/Header")), {}, start, false); // any file
        if (!files.empty())
        {
            Ctx().settings.remote.ignoredFile = files.front();
            UpdateRemoteIgnored();
        }
        co_return;
    }

    void SettingsDialog::OnClearRemoteIgnored(IInspectable const&, RoutedEventArgs const&)
    {
        Ctx().settings.remote.ignoredFile.clear();
        UpdateRemoteIgnored();
    }

    // Explorer opens the folder with the latest record selected; before the first run, the empty folder is selected in the one
    // above it.
    void SettingsDialog::OnRemoteRecordsOpen(IInspectable const&, RoutedEventArgs const&)
    {
        fs::path const folder = RemoteRecordsFolder();
        std::error_code ec;
        if (!folder.empty()) fs::create_directories(folder, ec);
        fs::path shown;
        std::error_code unread;
        for (fs::directory_iterator it(folder, unread), end; !unread && it != end; it.increment(unread))
            if (it->path().filename().native().starts_with(L"run-") && it->path().native() > shown.native()) shown = it->path(); // named by their time
        if (shown.empty()) shown = folder;
        DWORD error = folder.empty() ? ERROR_PATH_NOT_FOUND : static_cast<DWORD>(ec.value());
        if (!error)
        {
            HRESULT result = E_FAIL;
            if (PIDLIST_ABSOLUTE pidl = ILCreateFromPathW(shown.c_str()))
            {
                result = SHOpenFolderAndSelectItems(pidl, 0, nullptr, 0);
                ILFree(pidl);
            }
            if (FAILED(result)) error = static_cast<DWORD>(result);
        }
        RemoteRecordsNote().Text(error ? StrF(L"RemoteRecordsFailed", {SystemErrorText(error)}) : Str(L"RemoteRecordsNote/Text"));
    }

    // ---- graphics cards ----------------------------------------------------------------------------------------

    // One check box per CUDA device, labelled "name (memory)". The ticked ones are the saved choice as it resolves
    // against the cards present (Gpus.h); a card the engine does not support is shown disabled. With a single usable
    // card it is ticked and disabled, and at least one card always stays ticked.
    void SettingsDialog::BuildGpuList()
    {
        GpuList().Children().Clear();
        m_gpuBoxes.clear();
        m_gpus = ListGpus(Ctx().engine);
        GpuNone().Visibility(m_gpus.empty() ? Visibility::Visible : Visibility::Collapsed);
        size_t usable = 0;
        for (auto const& g : m_gpus)
            if (g.supported) ++usable;
        auto& s = Ctx().settings;
        GpuChoice choice = ResolveGpus(s.gpus, m_gpus);
        if (usable == 1)
        {
            // The only usable card is the one in use, even when card 0 (the default) is one the engine cannot use.
            for (auto const& g : m_gpus)
                if (g.supported && std::find(choice.devices.begin(), choice.devices.end(), g.index) == choice.devices.end())
                {
                    s.gpus = {g.uuid};
                    choice = ResolveGpus(s.gpus, m_gpus);
                }
        }
        for (auto const& g : m_gpus)
        {
            std::wstring const memory = StrF(L"GpuMemory", {std::to_wstring(std::lround(double(g.totalBytes) / 1073741824.0))}).c_str();
            std::wstring const name = FromUtf8(g.name);
            std::wstring const label = std::wstring(StrF(g.supported ? L"GpuCard" : L"GpuCardUnsupported", {name, memory}));
            CheckBox box;
            box.Content(box_value(label));
            Automation::AutomationProperties::SetName(box, hstring(label));
            box.Tag(box_value(g.index));
            box.IsChecked(g.supported && std::find(choice.devices.begin(), choice.devices.end(), g.index) != choice.devices.end());
            box.IsEnabled(g.supported && usable > 1);
            box.Click({get_weak(), &SettingsDialog::OnGpuClicked}); // weak: the dialog owns the box
            GpuList().Children().Append(box);
            m_gpuBoxes.push_back(box);
        }
    }

    void SettingsDialog::OnGpuClicked(IInspectable const& sender, RoutedEventArgs const&)
    {
        if (m_loading) return;
        auto const clicked = sender.as<CheckBox>();
        std::vector<int32_t> chosen;
        for (auto const& box : m_gpuBoxes)
            if (box.IsChecked().GetBoolean()) chosen.push_back(unbox_value<int32_t>(box.Tag()));
        if (chosen.empty())
        {
            // The last card cannot be unticked.
            clicked.IsChecked(true);
            chosen.push_back(unbox_value<int32_t>(clicked.Tag()));
        }
        else if (chosen.size() > kMaxGpus)
        {
            // One engine uses at most eight cards.
            clicked.IsChecked(false);
            chosen.erase(std::remove(chosen.begin(), chosen.end(), unbox_value<int32_t>(clicked.Tag())), chosen.end());
        }
        // Saved by card UUID, so the choice follows the card when the numbering changes. The main window reloads the
        // model on the new cards when this dialog closes.
        Ctx().settings.gpus = GpusToSave(m_gpus, chosen);
    }

    // ---- about -------------------------------------------------------------------------------------------------

    void SettingsDialog::LoadAbout()
    {
        AboutTitle().Text(StrF(L"AboutTitleFormat", {kAppName, FromUtf8(kAppVersion)}));
        AboutVersions().Text(Str(L"AboutText"));
        std::ifstream f(fs::path(Ctx().homeDir) / L"THIRD_PARTY_NOTICES.md", std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        NoticesText().Text(text.empty() ? Str(L"NoticesMissing") : hstring(FromUtf8(text)));
    }
}
