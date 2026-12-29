// The model drop-down's commands, the first-run banner's actions, the models and VAE folders, and the downloads of
// the official files (UI design 7), plus what the Settings dialog asks of them (srup_app::ModelsHost).
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "Colorize.h"
#include "Pickers.h"
#include "SelectionModel.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace srup_app
{
    // Fits the messages' "The {0} ...": "INT8 model", "Vintage film adapter".
    std::wstring DownloadName(DownloadFile const& f)
    {
        if (!f.name) return std::wstring(Str(f.nameKey));
        if (f.kind == DownloadKind::Selection) return f.name; // "Selection model"
        return std::wstring(StrF(L"PageNameAdapter", {f.name}));
    }

    // As the Color model list has it, under its group's heading.
    std::wstring PageRowName(DownloadFile const& f) { return f.name ? std::wstring(f.name) : DownloadName(f); }

    hstring PageGroupName(PageGroup group)
    {
        switch (group)
        {
        case PageGroup::Colors: return Str(L"GroupColors");
        case PageGroup::Tones: return Str(L"GroupTones");
        case PageGroup::Styles: return Str(L"GroupStyles");
        case PageGroup::Selection: return Str(L"GroupSelection");
        default: return {};
        }
    }

    // "INT8 model, 4.0 GB, about 6.6 GB of graphics memory": the three things to choose by (UI design 7).
    std::wstring DownloadChoiceText(DownloadFile const& f)
    {
        if (!f.deviceBytes) return std::wstring(StrF(L"DownloadChoicePlain", {DownloadName(f), FormatBytes(f.bytes)}));
        return std::wstring(StrF(L"DownloadChoice", {DownloadName(f), FormatBytes(f.bytes), FormatBytes(f.deviceBytes)}));
    }

    std::wstring DownloadNoteText(DownloadFile const& f) { return f.note ? f.note : f.noteKey ? std::wstring(Str(f.noteKey)) : std::wstring(); }

    namespace
    {
        std::wstring Duration(double seconds)
        {
            long const s = std::max(1L, std::lround(seconds));
            if (s < 60) return std::to_wstring(s) + L" s";
            if (s < 3600) return std::to_wstring(s / 60) + L" min";
            return std::to_wstring(s / 3600) + L" h " + std::to_wstring((s % 3600) / 60) + L" min";
        }
    }

    std::wstring DownloadFailureText(Downloader::Status const& s)
    {
        DownloadFile const& f = DownloadAt(s.key);
        std::wstring const name = f.kind == DownloadKind::Selection ? std::wstring(Str(L"DownloadNameSelection")) : DownloadName(f); // inside a sentence
        switch (s.failure)
        {
        case Downloader::Failure::Network: return std::wstring(StrF(L"MsgDownloadNetwork", {name, s.detail}));
        case Downloader::Failure::Http: return std::wstring(StrF(L"MsgDownloadHttp", {name, s.httpStatus ? L"HTTP " + std::to_wstring(s.httpStatus) : s.detail}));
        case Downloader::Failure::DiskFull: return std::wstring(StrF(L"MsgDownloadDiskFull", {name, s.folder, FormatBytes(s.needed), FormatBytes(s.available)}));
        case Downloader::Failure::Damaged: return std::wstring(StrF(L"MsgDownloadDamaged", {name}));
        case Downloader::Failure::CannotWrite:
        default: return std::wstring(StrF(L"MsgDownloadCannotWrite", {name, s.folder, s.detail}));
        }
    }

    std::wstring DownloadStatusText(Downloader::Status const& s)
    {
        std::wstring const name = DownloadName(DownloadAt(s.key));
        std::wstring const done = FormatBytes(s.done), total = FormatBytes(s.total);
        switch (s.state)
        {
        case Downloader::State::Queued: return std::wstring(StrF(L"DownloadQueued", {name}));
        case Downloader::State::Connecting: return std::wstring(StrF(L"DownloadConnecting", {name}));
        case Downloader::State::Downloading:
            if (s.rate > 0 && s.total > s.done)
                return std::wstring(StrF(L"DownloadProgress", {name, done, total, FormatBytes(uint64_t(s.rate)), Duration(double(s.total - s.done) / s.rate)}));
            return std::wstring(StrF(L"DownloadProgressPlain", {name, done, total}));
        case Downloader::State::Verifying:
            return std::wstring(StrF(L"DownloadVerifying", {name, std::to_wstring(s.total ? s.done * 100 / s.total : 0)}));
        case Downloader::State::Paused: return std::wstring(StrF(L"DownloadPaused", {name, done, total}));
        case Downloader::State::Done: return name;
        case Downloader::State::Failed:
        default: return std::wstring(StrF(L"DownloadStopped", {name, done, total}));
        }
    }
}

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        constexpr wchar_t kCommandFolder[] = L"command:folder";
        constexpr wchar_t kCommandDownloads[] = L"command:downloads";

        std::wstring FileNameOf(std::wstring const& path)
        {
            size_t slash = path.find_last_of(L"\\/");
            return slash == std::wstring::npos ? path : path.substr(slash + 1);
        }

        // A command entry: an icon and italic text under the models, so the difference does not rest on italic alone.
        ComboBoxItem CommandItem(std::wstring const& textW, wchar_t const* glyph, wchar_t const* tag)
        {
            hstring const text(textW);
            StackPanel panel;
            panel.Orientation(Orientation::Horizontal);
            panel.Spacing(8);
            FontIcon icon;
            icon.Glyph(glyph);
            icon.FontSize(14);
            TextBlock label;
            label.Text(text);
            label.FontStyle(Windows::UI::Text::FontStyle::Italic);
            panel.Children().Append(icon);
            panel.Children().Append(label);
            ComboBoxItem item;
            item.Content(panel);
            item.Tag(box_value(tag));
            Automation::AutomationProperties::SetName(item, text);
            return item;
        }

        HyperlinkButton LinkButton(std::wstring const& text, std::function<void()> action)
        {
            HyperlinkButton b;
            b.Content(box_value(text));
            b.Padding(ThicknessHelper::FromLengths(0, 2, 0, 2));
            b.Click([action = std::move(action)](auto const&, auto const&) { action(); });
            return b;
        }

        // A product token has no spaces: "SR-Upscale/0.1.0". Nothing about the user or the machine.
        std::wstring UserAgent() { return L"SR-Upscale/" + FromUtf8(kAppVersion); }

        // The first name not taken: "tone-1.safetensors", "tone-1 (2).safetensors". Downloads replace no file they do not know.
        std::wstring FreeName(std::wstring const& folder, std::wstring const& fileName)
        {
            std::wstring name = fileName;
            size_t const dot = fileName.find_last_of(L'.');
            for (int i = 2; i < 100 && GetFileAttributesW((folder + L"\\" + name).c_str()) != INVALID_FILE_ATTRIBUTES; ++i)
                name = fileName.substr(0, dot) + L" (" + std::to_wstring(i) + L")" + fileName.substr(dot);
            return name;
        }

        bool SameFolder(std::wstring a, std::wstring b)
        {
            while (!a.empty() && (a.back() == L'\\' || a.back() == L'/')) a.pop_back();
            while (!b.empty() && (b.back() == L'\\' || b.back() == L'/')) b.pop_back();
            return _wcsicmp(a.c_str(), b.c_str()) == 0;
        }
    }

    // ---- the drop-down -----------------------------------------------------------------------------------------

    // The checkpoints, then under a separator the commands: "Choose folder..." and, while an upscaler of the catalogue
    // is not in the list, "Download models...", which opens Settings at Models: one command however many files the
    // catalogue holds. Selects the last used model, or the first one; never a command (UI design 7).
    bool MainWindow::RebuildModelCombo()
    {
        auto& s = Ctx().settings;
        std::vector<std::wstring> names;
        for (auto const& m : m_catalog.transformers) names.push_back(DescribeModel(m.info));
        // A file name is added where two files would read the same.
        for (size_t i = 0; i < names.size(); ++i)
            for (size_t j = 0; j < names.size(); ++j)
                if (i != j && names[i].rfind(DescribeModel(m_catalog.transformers[j].info), 0) == 0)
                {
                    names[i] = DescribeModel(m_catalog.transformers[i].info) + L" (" + FileNameOf(m_catalog.transformers[i].path) + L")";
                    break;
                }
        bool const downloads = !OfferedUpscalers(false).empty();

        hstring placeholder = m_catalog.folderMissing ? StrF(m_catalog.createError.empty() ? L"ModelComboFolderMissing" : L"ModelStatusCannotCreate",
                                                             {m_catalog.modelsFolder})
                              : m_catalog.transformers.empty() ? Str(L"ModelComboEmpty")
                                                               : Str(L"ModelComboPlaceholder");
        std::vector<std::wstring> signature;
        signature.push_back(std::wstring(placeholder));
        for (size_t i = 0; i < names.size(); ++i) signature.push_back(m_catalog.transformers[i].path + L"|" + names[i]);
        if (downloads) signature.push_back(L"downloads");
        if (signature == m_comboSignature) return false;
        m_comboSignature = signature;

        m_loading = true;
        ModelCombo().PlaceholderText(placeholder);
        auto items = ModelCombo().Items();
        items.Clear();
        int32_t selected = -1;
        for (size_t i = 0; i < m_catalog.transformers.size(); ++i)
        {
            auto const& m = m_catalog.transformers[i];
            ComboBoxItem item;
            item.Content(box_value(names[i]));
            item.Tag(box_value(m.path));
            ToolTipService::SetToolTip(item, box_value(m.path));
            if (selected < 0 && SamePath(m.path, s.model)) selected = static_cast<int32_t>(i);
            items.Append(item);
        }
        if (selected < 0 && !s.model.empty())
            for (size_t i = 0; i < m_catalog.transformers.size() && selected < 0; ++i)
                if (_wcsicmp(FileNameOf(m_catalog.transformers[i].path).c_str(), FileNameOf(s.model).c_str()) == 0) selected = static_cast<int32_t>(i);
        if (selected < 0 && !m_catalog.transformers.empty()) selected = 0;

        if (!m_catalog.transformers.empty())
        {
            // The separator: an entry that cannot be chosen, skipped by the arrow keys.
            Border line;
            line.Height(1);
            line.HorizontalAlignment(HorizontalAlignment::Stretch);
            line.Style(Application::Current().Resources().Lookup(box_value(L"MenuSeparatorLineStyle")).as<Microsoft::UI::Xaml::Style>());
            ComboBoxItem separator;
            separator.Content(line);
            separator.IsEnabled(false);
            separator.HorizontalContentAlignment(HorizontalAlignment::Stretch);
            separator.MinHeight(0);
            separator.Padding(ThicknessHelper::FromLengths(8, 4, 8, 4));
            Automation::AutomationProperties::SetAccessibilityView(separator, Automation::Peers::AccessibilityView::Raw);
            items.Append(separator);
        }
        items.Append(CommandItem(std::wstring(Str(L"ChooseFolderCommand")), L"", kCommandFolder));
        if (downloads) items.Append(CommandItem(std::wstring(Str(L"DownloadModelsCommand")), L"", kCommandDownloads));

        ModelCombo().SelectedIndex(selected);
        m_comboIndex = selected;
        m_loading = false;
        return true;
    }

    void MainWindow::OnModelDropDownOpened(IInspectable const&, IInspectable const&)
    {
        m_comboOpen = true;
        // A file copied in while the application runs appears without a restart (UI design 7); identification is
        // cached by path, size and date, so this reads only new files.
        if (m_engine && !m_scanPending) RescanModels(false, true);
    }

    void MainWindow::OnModelDropDownClosed(IInspectable const&, IInspectable const&)
    {
        // Later, not now: the selection a click or Enter commits may arrive after the list has closed.
        DispatcherQueue().TryEnqueue(Microsoft::UI::Dispatching::DispatcherQueuePriority::Low, [weak = get_weak()] {
            if (auto self = weak.get()) self->m_comboOpen = false;
        });
    }

    void MainWindow::RunModelCommand(std::wstring const& tag)
    {
        if (tag == kCommandFolder) ChooseModelsFolder();
        else if (tag == kCommandDownloads) OpenSettings(true);
    }

    // ---- folders -----------------------------------------------------------------------------------------------

    void MainWindow::ChooseModelsFolder()
    {
        std::wstring const folder = PickFolder(m_hwnd, std::wstring(Str(L"PickModelsFolderTitle")), Ctx().ModelsFolder());
        if (!folder.empty()) ChangeModelsFolder(folder);
    }

    void MainWindow::ChooseVaeFolder()
    {
        std::wstring const folder = PickFolder(m_hwnd, std::wstring(Str(L"PickVaeFolderTitle")), VaeTarget());
        if (!folder.empty()) ChangeVaeFolder(folder);
    }

    // The VAE is looked for again in and around a new models folder unless its folder was chosen by hand (UI design 7).
    void MainWindow::ChangeModelsFolder(std::wstring const& folder)
    {
        auto& s = Ctx().settings;
        std::wstring stored = folder.empty() || SameFolder(folder, Ctx().DefaultModelsFolder()) ? std::wstring() : Ctx().StoredPath(folder);
        if (SameFolder(stored, s.modelsFolder))
        {
            RescanModels(false, true);
            return;
        }
        s.modelsFolder = stored;
        if (!s.vaeFolderManual) s.vaeFolder.clear();
        SaveSettingsOrSay();
        RescanModels(!m_running);
    }

    void MainWindow::ChangeVaeFolder(std::wstring const& folder)
    {
        auto& s = Ctx().settings;
        if (folder.empty())
        {
            s.vaeFolder.clear();
            s.vaeFolderManual = false;
        }
        else
        {
            s.vaeFolder = Ctx().StoredPath(folder);
            s.vaeFolderManual = true; // chosen by hand: always wins, never searched
        }
        SaveSettingsOrSay();
        RescanModels(!m_running);
    }

    // Where a downloaded colorizer goes: res\colorize, where LoadColorModels lists them (no trailing backslash).
    std::wstring MainWindow::ColorizeFolder() const { return Ctx().exeDir + L"colorize"; }
    std::wstring MainWindow::AdapterFolder() const { return Ctx().exeDir + L"adapters"; } // colour adapters likewise
    std::wstring MainWindow::SignalFolder() const { return Ctx().exeDir + L"signals"; }
    std::wstring MainWindow::StyleFolder() const { return Ctx().exeDir + L"styles"; }
    std::wstring MainWindow::SelectionFolder() const { return Ctx().exeDir + L"selection"; }

    // Where a downloaded VAE goes: the VAE folder when one is settled or chosen, else the models folder (UI design 7).
    std::wstring MainWindow::VaeTarget() const
    {
        auto const& s = Ctx().settings;
        if (!s.vaeFolder.empty()) return Ctx().ResolvedPath(s.vaeFolder);
        if (!m_catalog.vaeFolder.empty()) return m_catalog.vaeFolder;
        return Ctx().ModelsFolder();
    }

    ModelFile const& MainWindow::ActiveVae() const
    {
        return Ctx().settings.fastVae && !m_catalog.tinyVae.path.empty() ? m_catalog.tinyVae : m_catalog.vae;
    }

    // ---- downloads ---------------------------------------------------------------------------------------------

    // The VAE: any VAE will do. The selection model: that version or a later one. An upscaler: a file the engine identified as
    // that one (model, generation, precision).
    bool MainWindow::Installed(DownloadFile const& f) const
    {
        if (std::string_view(f.id) == "taef1") return !m_catalog.tinyVae.path.empty();
        if (f.kind == DownloadKind::Vae) return !m_catalog.vae.path.empty();
        if (f.kind == DownloadKind::Selection) return HasSelectionModel() && !LaterVersion(f.id, m_selectionModel->id);
        if (f.group != PageGroup::None) return m_adapters && m_adapters->Has(f.id, f.variant);
        std::string_view const id = f.id;
        srup_variant const variant = id == "flash-int8" ? SRUP_VARIANT_FLASH : SRUP_VARIANT_4B;
        srup_precision const precision = id == "bf16" ? SRUP_PRECISION_BF16 : SRUP_PRECISION_INT8_CONVROT;
        for (auto const& m : m_catalog.transformers)
            if (m.info.variant == variant && m.info.generation == SRUP_GEN_B && m.info.precision == precision) return true;
        return false;
    }

    std::wstring const& MainWindow::SelectionModelFile() const
    {
        if (!m_selectionModel)
        {
            std::wstring path = FindSelectionModel(SelectionFolder());
            std::string id = path.empty() ? std::string() : SafetensorsMetadata(path, "id");
            m_selectionModel = SelectionFound{std::move(path), std::move(id)};
        }
        return m_selectionModel->path;
    }

    bool MainWindow::HasSelectionModel() const { return !SelectionModelFile().empty(); }

    // Its folder looked at again, for a file that was put there or taken away by hand.
    void MainWindow::RenewSelectionModel()
    {
        auto const before = std::exchange(m_selectionModel, std::nullopt);
        if (before && before->path != SelectionModelFile()) OnSelectionModelChanged();
    }

    // Another file is the selection model now, or there is none any more: the Settings dialog's list and the Touch-up panel follow.
    void MainWindow::OnSelectionModelChanged()
    {
        UpdateDownloadUi();
        NotifyModelsListener(true);
        UpdateTouchUi();
    }

    std::optional<Downloader::Status> MainWindow::DownloadState(DownloadFile const& f) const
    {
        if (!m_downloader) return std::nullopt;
        return m_downloader->Find(DownloadKey(f));
    }

    // A signal or a style for the 4B model runs on any of those: with one there, the model it names is not needed too.
    DownloadFile const* MainWindow::Needed(DownloadFile const& f) const
    {
        DownloadFile const* need = f.needs ? FindDownload(f.needs) : nullptr;
        if (!need || Installed(*need)) return nullptr;
        if (f.variant == SRUP_VARIANT_4B && std::any_of(m_catalog.transformers.begin(), m_catalog.transformers.end(),
                                                           [](ModelFile const& m) { return m.info.variant == SRUP_VARIANT_4B; }))
            return nullptr;
        return need;
    }

    // The project's page, read when its list is opened and never before: the application goes online only when asked.
    void MainWindow::ReadPage()
    {
        if (m_page.state == PageState::Reading || !m_engine) return;
        m_page.state = PageState::Reading;
        if (!m_pageReader)
        {
            wchar_t host[256]{}; // for tests: a server that answers like the page's
            DWORD const n = GetEnvironmentVariableW(L"SRUP_MODEL_PAGE", host, DWORD(std::size(host)));
            m_pageReader = std::make_shared<ModelPage>(UserAgent(), n > 0 && n < std::size(host) ? std::wstring(host) : L"https://huggingface.co");
        }
        [](winrt::weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, std::shared_ptr<ModelPage> reader) -> winrt::fire_and_forget {
            co_await winrt::resume_background();
            auto const listing = std::make_shared<PageListing>(reader->Read(Ctx().engine));
            dispatcher.TryEnqueue([weak, listing] {
                auto self = weak.get();
                if (!self || self->m_closing) return;
                PageView& page = self->m_page;
                page.state = listing->ok ? PageState::Ready : PageState::Failed;
                page.error = listing->error;
                if (listing->ok)
                {
                    page.newer = listing->newer;
                    page.files.clear();
                    for (PageFile const& f : listing->files) page.files.push_back(&AddPageFile(f));
                    self->UpdateColorUi(); // names of what is not installed
                }
                self->NotifyModelsListener(false);
            });
        }(get_weak(), DispatcherQueue(), m_pageReader);
        NotifyModelsListener(false);
    }

    std::vector<DownloadFile const*> MainWindow::OfferedUpscalers(bool firstRunOnly) const
    {
        std::vector<DownloadFile const*> out;
        for (auto const& f : DownloadFiles())
            if (f.kind == DownloadKind::Upscaler && (!firstRunOnly || f.firstRun) && !Installed(f) && !DownloadState(f)) out.push_back(&f);
        return out;
    }

    // A model is saved into the models folder, the VAE into the VAE folder, a file of the page into the application's own
    // folder for its kind (made if missing). What the file needs and is missing (a model: the VAE; a signal or a style: its
    // model; the selection model: nothing) comes with it, first (UI design 7).
    void MainWindow::StartDownload(DownloadFile const& f)
    {
        if (!m_downloader)
        {
            auto dispatcher = DispatcherQueue();
            m_downloader = std::make_unique<Downloader>(
                UserAgent(), [dispatcher](std::function<void()> fn) { dispatcher.TryEnqueue([fn = std::move(fn)] { fn(); }); },
                [this](Downloader::Status const& s, bool removed) { OnDownloadChanged(s, removed); });
        }
        auto request = [this](DownloadFile const& o) {
            Downloader::Request r;
            r.key = DownloadKey(o);
            r.url = o.url;
            bool const own = o.group != PageGroup::None;
            r.folder = o.kind == DownloadKind::Vae         ? VaeTarget()
                       : o.kind == DownloadKind::Signal    ? SignalFolder()
                       : o.kind == DownloadKind::Style     ? StyleFolder()
                       : o.kind == DownloadKind::Selection ? SelectionFolder()
                                                           : Ctx().ModelsFolder();
            r.fileName = own ? FreeName(r.folder, o.fileName) : std::wstring(o.fileName);
            r.bytes = o.bytes;
            r.sha256 = o.sha256;
            // The same rule as the scan (RescanModels); the page's files go to the application's own folders.
            r.createFolder = own || Ctx().IsDefaultModelsFolder(r.folder);
            return r;
        };
        if (DownloadFile const* need = Needed(f))
        {
            auto st = DownloadState(*need);
            if (!st || st->state == Downloader::State::Paused || st->state == Downloader::State::Failed) StartDownload(*need); // and what that needs
        }
        m_downloader->Start(request(f));
    }

    void MainWindow::PauseDownload(DownloadFile const& f)
    {
        if (m_downloader) m_downloader->Pause(DownloadKey(f));
    }

    void MainWindow::CancelDownload(DownloadFile const& f)
    {
        if (m_downloader) m_downloader->Cancel(DownloadKey(f));
    }

    void MainWindow::OnDownloadChanged(Downloader::Status const& s, bool removed)
    {
        if (m_closing) return;
        DownloadFile const& f = DownloadAt(s.key);
        bool const progressOnly = !removed && (s.state == Downloader::State::Downloading || s.state == Downloader::State::Verifying);
        if (!removed && s.state == Downloader::State::Done)
        {
            m_downloader->Forget(s.key); // its row goes; the file is now in the list
            if (f.kind == DownloadKind::Selection)
            {
                m_selectionModel.reset();
                ShowMessage(Str(L"MsgSelectionDownloaded"), InfoBarSeverity::Success);
                OnSelectionModelChanged();
                return;
            }
            if (f.group != PageGroup::None)
            {
                // Listed under Color model (or in use by Recover tones) at once; it loads on the card at its first use.
                std::wstring const jobs = JobKey(0);
                if (m_adapters && f.kind == DownloadKind::Signal) m_adapters->Scan(Ctx().engine, SignalFolder() + L"\\", Adapters::Folder::Signals);
                if (m_adapters && f.kind == DownloadKind::Style) m_adapters->Scan(Ctx().engine, StyleFolder() + L"\\", Adapters::Folder::Styles);
                if (m_adapters) RenewColorChoice(); // the first one here: chosen
                Adapters::Entry const* const tone = f.group == PageGroup::Tones && m_adapters ? m_adapters->LatestTone(true) : nullptr;
                if (tone && tone->info.id != std::string_view(f.id))
                    ShowMessage(StrF(L"MsgToneSuperseded", {to_hstring(f.id), to_hstring(tone->info.id)}), InfoBarSeverity::Informational);
                else if (tone)
                    ShowMessage(StrF(Ctx().settings.options.tone ? L"MsgToneInUse" : L"MsgToneDownloaded", {to_hstring(f.id)}), InfoBarSeverity::Success);
                else ShowMessage(StrF(L"MsgColorizerDownloaded", {DownloadName(f)}), InfoBarSeverity::Success);
                UpdateColorUi();
                // A later version replaces the one before it at once; and a guided colorizer that was missing has other tiles.
                if (f.group == PageGroup::Tones || JobKey(0) != jobs) OnToneChanged();
                else
                {
                    EnsureColorEstimate(m_current); // the one a restored result asked for: in use from now on
                    OnPostOptionsChanged(true);
                }
                UpdateDownloadUi();
                NotifyModelsListener(true);
                return;
            }
            ShowMessage(StrF(L"MsgDownloadDone", {DownloadName(f)}), InfoBarSeverity::Success);
            RescanModels(!m_running, true); // a first model is selected and loads, as at startup
            return;
        }
        if (!removed && s.state == Downloader::State::Failed) ReportDownloadFailure(s);
        if (progressOnly) UpdateDownloadUi();
        else UpdateModelUi(); // the banner's buttons and the drop-down's entries follow the downloads
        NotifyModelsListener(false);
    }

    void MainWindow::ReportDownloadFailure(Downloader::Status const& s)
    {
        DownloadFile const& f = DownloadAt(s.key);
        std::vector<std::pair<hstring, std::function<void()>>> actions;
        auto retry = [this, &f] { StartDownload(f); };
        hstring const text(DownloadFailureText(s));
        switch (s.failure)
        {
        case Downloader::Failure::Network:
            actions.push_back({Str(L"DownloadResume"), retry});
            break;
        case Downloader::Failure::Http:
            actions.push_back({Str(L"DownloadRetry"), retry});
            break;
        case Downloader::Failure::DiskFull:
            actions.push_back({Str(L"DownloadRetry"), retry});
            break;
        case Downloader::Failure::Damaged:
            actions.push_back({Str(L"DownloadRetry"), retry});
            break;
        case Downloader::Failure::CannotWrite:
        default:
            // The target cannot be written to: the application's own models folder instead (UI design 7).
            if (f.group == PageGroup::None && !SameFolder(s.folder, Ctx().DefaultModelsFolder()))
                actions.push_back({Str(L"UseAppModelsFolder"), [this, &f] {
                                       if (f.kind == DownloadKind::Vae) ChangeVaeFolder(Ctx().DefaultModelsFolder());
                                       else ChangeModelsFolder(L"");
                                       if (m_downloader) m_downloader->Forget(DownloadKey(f));
                                       StartDownload(f);
                                   }});
            else actions.push_back({Str(L"DownloadRetry"), retry});
            break;
        }
        ShowMessageActions(text, InfoBarSeverity::Error, std::move(actions));
    }

    // One line per download under the model box, with a progress bar and Pause or Resume and Cancel; and, when no
    // VAE is found and none is coming, the two ways out (UI design 7).
    void MainWindow::UpdateDownloadUi()
    {
        std::vector<Downloader::Status> all = m_downloader ? m_downloader->All() : std::vector<Downloader::Status>{};
        std::erase_if(all, [](Downloader::Status const& s) { return s.state == Downloader::State::Done; });

        for (auto it = m_downloadRows.begin(); it != m_downloadRows.end();)
        {
            bool const keep = std::any_of(all.begin(), all.end(), [&](Downloader::Status const& s) { return s.key == it->first; });
            if (keep)
            {
                ++it;
                continue;
            }
            uint32_t index = 0;
            if (DownloadPanel().Children().IndexOf(it->second.panel, index)) DownloadPanel().Children().RemoveAt(index);
            it = m_downloadRows.erase(it);
        }

        bool vaeComing = false;
        for (auto const& s : all)
        {
            DownloadFile const& f = DownloadAt(s.key);
            if (f.kind == DownloadKind::Vae) vaeComing = true;
            auto found = m_downloadRows.find(s.key);
            if (found == m_downloadRows.end())
            {
                DownloadRow row;
                row.panel = StackPanel();
                row.panel.Spacing(2);
                row.text = TextBlock();
                row.text.Style(Application::Current().Resources().Lookup(box_value(L"CaptionTextBlockStyle")).as<Microsoft::UI::Xaml::Style>());
                row.text.TextWrapping(TextWrapping::Wrap);
                row.bar = ProgressBar();
                row.bar.Maximum(1);
                StackPanel links;
                links.Orientation(Orientation::Horizontal);
                links.Spacing(12);
                row.pause = LinkButton(std::wstring(Str(L"DownloadPause")), [this, &f] {
                    auto st = DownloadState(f);
                    if (st && (st->state == Downloader::State::Paused || st->state == Downloader::State::Failed)) StartDownload(f);
                    else PauseDownload(f);
                });
                row.cancel = LinkButton(std::wstring(Str(L"DownloadCancel")), [this, &f] { CancelDownload(f); });
                Automation::AutomationProperties::SetName(row.bar, hstring(DownloadName(f)));
                Automation::AutomationProperties::SetName(row.cancel, hstring(std::wstring(Str(L"DownloadCancel")) + L": " + DownloadName(f)));
                links.Children().Append(row.pause);
                links.Children().Append(row.cancel);
                row.panel.Children().Append(row.text);
                row.panel.Children().Append(row.bar);
                row.panel.Children().Append(links);
                DownloadPanel().Children().Append(row.panel);
                found = m_downloadRows.emplace(s.key, row).first;
            }
            DownloadRow& row = found->second;
            bool const active = s.state != Downloader::State::Paused && s.state != Downloader::State::Failed;
            row.text.Text(DownloadStatusText(s));
            row.bar.IsIndeterminate(s.state == Downloader::State::Queued || s.state == Downloader::State::Connecting);
            row.bar.Value(s.total ? double(s.done) / double(s.total) : 0.0);
            row.bar.ShowPaused(s.state == Downloader::State::Paused);
            row.bar.ShowError(s.state == Downloader::State::Failed);
            hstring const pause = Str(active ? L"DownloadPause" : s.state == Downloader::State::Failed ? L"DownloadRetry" : L"DownloadResume");
            row.pause.Content(box_value(pause));
            Automation::AutomationProperties::SetName(row.pause, hstring(std::wstring(pause) + L": " + DownloadName(f)));
        }
        DownloadPanel().Visibility(m_downloadRows.empty() ? Visibility::Collapsed : Visibility::Visible);

        // With no model at all the banner speaks instead: a model's download fetches the VAE too.
        bool const noVae = m_engine && !m_catalog.folderMissing && !m_catalog.transformers.empty() && m_catalog.vae.path.empty() &&
                           m_modelState != ModelState::Scanning && !vaeComing;
        if (noVae && VaeActions().Children().Size() == 0)
        {
            VaeActions().Children().Append(LinkButton(std::wstring(Str(L"ChooseVaeFolderCommand")), [this] { ChooseVaeFolder(); }));
            if (DownloadFile const* vae = FindDownload("vae"))
                VaeActions().Children().Append(LinkButton(std::wstring(StrF(L"DownloadVaeCommand", {FormatBytes(vae->bytes)})),
                                                          [this, vae] { StartDownload(*vae); }));
        }
        VaeActions().Visibility(noVae ? Visibility::Visible : Visibility::Collapsed);
    }

    // The banner's buttons are the drop-down's commands (UI design 7): "Choose folder..." and one drop-down button
    // "Download a model" whose menu lists the upscalers of the catalogue, the suggested one first, each with its size
    // and graphics memory: one button however many files are offered. A model's download fetches the VAE too.
    void MainWindow::UpdateBannerActions(bool noModel, bool folderMissing)
    {
        std::vector<std::pair<hstring, std::function<void()>>> actions;
        if (noModel || folderMissing) actions.push_back({Str(L"ChooseFolderCommand"), [this] { ChooseModelsFolder(); }});
        std::vector<DownloadFile const*> const offered = noModel ? OfferedUpscalers(true) : std::vector<DownloadFile const*>{};
        // Not when it is the application's own folder that cannot be made: only another folder helps then.
        if (folderMissing && m_catalog.createError.empty())
            actions.push_back({Str(L"UseAppModelsFolder"), [this] { ChangeModelsFolder(L""); }});
        std::wstring signature;
        for (auto const& a : actions) signature += std::wstring(a.first) + L"\n";
        for (DownloadFile const* f : offered) signature += L"download:" + FromUtf8(f->id) + L"\n";
        if (signature == m_bannerActions) return;
        m_bannerActions = signature;
        if (actions.empty() && offered.empty())
        {
            ModelBanner().Content(nullptr);
            return;
        }
        StackPanel panel;
        panel.Orientation(Orientation::Horizontal);
        panel.Spacing(8);
        panel.Margin(ThicknessHelper::FromLengths(0, 0, 0, 8));
        auto button = [&panel](hstring const& label, std::function<void()> action) {
            Button b;
            b.Content(box_value(label));
            b.Click([action = std::move(action)](auto const&, auto const&) { action(); });
            panel.Children().Append(b);
        };
        if (!actions.empty()) button(actions.front().first, actions.front().second);
        if (!offered.empty())
        {
            MenuFlyout menu;
            menu.Placement(Microsoft::UI::Xaml::Controls::Primitives::FlyoutPlacementMode::BottomEdgeAlignedLeft);
            for (DownloadFile const* f : offered)
            {
                MenuFlyoutItem item;
                item.Text(hstring(DownloadChoiceText(*f)));
                if (std::wstring const note = DownloadNoteText(*f); !note.empty()) ToolTipService::SetToolTip(item, box_value(note));
                item.Click([this, f](auto const&, auto const&) { StartDownload(*f); });
                menu.Items().Append(item);
            }
            DropDownButton download;
            download.Content(box_value(Str(L"DownloadModelButton")));
            download.Flyout(menu);
            panel.Children().Append(download);
        }
        for (size_t i = 1; i < actions.size(); ++i) button(actions[i].first, actions[i].second);
        ModelBanner().Content(panel);
    }

    void MainWindow::NotifyModelsListener(bool catalogChanged)
    {
        if (auto listener = m_modelsListener) listener(catalogChanged);
    }
}
