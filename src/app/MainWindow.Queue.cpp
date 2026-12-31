// The main window's files and queue: Open, Open folder, drag and drop, paste, the queue list and the sizes shown for
// the current file (UI design, sections 4 and 6). Folder scans and size reads run on the thread pool; their results
// come back to the UI thread through the window's dispatcher queue.
#include "pch.h"
#include "MainWindow.xaml.h"
#include "QueueRow.h"

#include "AppContext.h"
#include "OutputSize.h"
#include "ImageInfo.h"
#include "Pickers.h"

#include <shlobj_core.h>

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace Windows::ApplicationModel::DataTransfer;
using namespace srup_app;

namespace
{
    // Its job is unfinished: the row stays until the job is continued or cancelled (Queue::Remove).
    bool PausedVideo(QueueItem const& q) { return q.kind == ItemKind::Video && q.state == ItemState::Paused; }

    std::wstring FileName(std::wstring const& path)
    {
        size_t p = path.find_last_of(L"\\/");
        return p == std::wstring::npos ? path : path.substr(p + 1);
    }

    std::wstring ParentFolder(std::wstring const& path)
    {
        size_t p = path.find_last_of(L"\\/");
        return p == std::wstring::npos ? std::wstring() : path.substr(0, p);
    }

    std::vector<std::wstring> PathsOf(Windows::Foundation::Collections::IVectorView<Windows::Storage::IStorageItem> const& items)
    {
        std::vector<std::wstring> paths;
        for (auto const& item : items)
        {
            std::wstring p(item.Path());
            if (!p.empty()) paths.push_back(std::move(p)); // virtual items (no file system path) cannot be opened
        }
        return paths;
    }
}

namespace winrt::SRUpscale::implementation
{
    // ---- adding files ------------------------------------------------------------------------------------------

    void MainWindow::OnOpenClick(IInspectable const&, RoutedEventArgs const&)
    {
        auto& s = Ctx().settings;
        std::wstring const images = ExtensionPattern(m_extensions), videos = VideoExtensionPattern();
        std::vector<FileFilter> filters{{std::wstring(Str(L"FilterImagesAndVideos")), images + L";" + videos},
                                        {std::wstring(Str(L"FilterImages")), images},
                                        {std::wstring(Str(L"FilterVideos")), videos},
                                        {std::wstring(Str(L"FilterAllFiles")), L"*.*"}};
        auto files = PickOpenFiles(m_hwnd, std::wstring(Str(L"OpenDialogTitle")), filters, s.lastOpenFolder, true);
        if (files.empty()) return;
        s.lastOpenFolder = ParentFolder(files.front());
        AddPaths(std::move(files));
    }

    void MainWindow::OnOpenFolderClick(IInspectable const&, RoutedEventArgs const&)
    {
        auto& s = Ctx().settings;
        auto folder = PickFolder(m_hwnd, std::wstring(Str(L"OpenFolderDialogTitle")), s.lastFolderFolder);
        if (folder.empty()) return;
        s.lastFolderFolder = folder;
        AddPaths({folder});
    }

    void MainWindow::OnDragOver(IInspectable const&, DragEventArgs const& e)
    {
        if (!e.DataView().Contains(StandardDataFormats::StorageItems())) return;
        e.AcceptedOperation(DataPackageOperation::Copy);
        e.DragUIOverride().Caption(Str(PictureRun() || m_videoRunning ? L"DropCaptionAdd" : L"DropCaptionOpen"));
        e.Handled(true);
    }

    fire_and_forget MainWindow::OnDrop(IInspectable const&, DragEventArgs const& e)
    {
        if (!e.DataView().Contains(StandardDataFormats::StorageItems())) co_return;
        e.Handled(true);
        auto weak = get_weak();
        auto deferral = e.GetDeferral();
        // The source program can go away or offer items that are not files: a message, not a crash.
        Windows::Foundation::Collections::IVectorView<Windows::Storage::IStorageItem> items{nullptr};
        hstring failure;
        try
        {
            items = co_await e.DataView().GetStorageItemsAsync();
        }
        catch (hresult_error const& ex)
        {
            failure = ex.message();
        }
        deferral.Complete();
        auto self = weak.get();
        if (!self) co_return;
        if (!items) self->ShowMessage(StrF(L"MsgDropFailed", {failure}), InfoBarSeverity::Error);
        else if (auto paths = PathsOf(items); !paths.empty()) self->AddPaths(std::move(paths));
        else self->ShowMessage(Str(L"MsgNothingToOpen"), InfoBarSeverity::Warning);
    }

    fire_and_forget MainWindow::PasteFromClipboard()
    {
        // Files copied in Explorer are pasted like a drop. Pasting a picture itself (no file behind it) needs an
        // in-memory source and comes with the upscale flow (milestone 5).
        auto weak = get_weak();
        try
        {
            // Throws while another program has the clipboard open (clipboard managers, remote desktop).
            auto content = Windows::ApplicationModel::DataTransfer::Clipboard::GetContent();
            if (!content.Contains(StandardDataFormats::StorageItems()))
            {
                if (content.Contains(StandardDataFormats::Bitmap())) PastePicture(content);
                co_return;
            }
            auto items = co_await content.GetStorageItemsAsync();
            auto self = weak.get();
            if (!self) co_return;
            if (auto paths = PathsOf(items); !paths.empty()) self->AddPaths(std::move(paths));
            else self->ShowMessage(Str(L"MsgNothingToOpen"), InfoBarSeverity::Warning);
        }
        catch (hresult_error const& ex)
        {
            if (auto self = weak.get()) self->ShowMessage(StrF(L"MsgPasteFailed", {ex.message()}), InfoBarSeverity::Error);
        }
    }

    // Expands the paths on the thread pool (a folder can hold thousands of files) and applies the result on the UI
    // thread. A newer add makes an unfinished scan stop and its result be dropped; one that joins the queue waits for it
    // instead (NextAdd), so that files handed over one after the other all arrive, each hand-over judged on its own.
    fire_and_forget MainWindow::AddPaths(std::vector<std::wstring> paths, bool append)
    {
        if (paths.empty()) co_return;
        append = append || PictureRun() || m_videoRunning; // else the videos waiting for their turn would go
        if (append && m_scanning)
        {
            m_addsWaiting.push_back(std::move(paths));
            co_return;
        }
        if (!append) m_addsWaiting.clear();
        m_scanning = true;
        auto weak = get_weak();
        auto generation = m_addGeneration;
        uint64_t const mine = ++*generation;
        ExtensionSet extensions = m_extensions;
        std::wstring suffix = Ctx().settings.suffix;
        auto dispatcher = DispatcherQueue();
        m_scanNote.clear();
        RunStatusText().Text(Str(L"QueueScanning"));

        co_await resume_background();
        // A single upscaled picture (PNG, JPEG or WebP) on its own restores its settings instead of being queued (UI design 6.2).
        if (paths.size() == 1)
        {
            DWORD const attributes = GetFileAttributesW(paths.front().c_str());
            if (attributes != INVALID_FILE_ATTRIBUTES && !(attributes & FILE_ATTRIBUTE_DIRECTORY))
            {
                DroppedResult d = ReadDroppedResult(paths.front());
                if (generation->load() != mine) co_return;
                if (d.state == SRUP_RECORD_VALID || d.state == SRUP_RECORD_NEWER)
                {
                    dispatcher.TryEnqueue([weak, d = std::move(d), generation, mine, append]() mutable {
                        auto self = weak.get();
                        if (!self || generation->load() != mine) return;
                        self->m_scanning = false;
                        self->RunStatusText().Text(L"");
                        auto const dropped = std::make_shared<DroppedResult>(std::move(d));
                        auto const open = [self, dropped, append] {
                            self->OnResultDropped(std::move(*dropped), append);
                            self->NextAdd();
                        };
                        if (append || self->PictureRun() || self->AnyRentedKept()) open(); // then nothing is replaced
                        else self->BeforeTouchLoss({.replaces = true}, open);
                    });
                    co_return;
                }
            }
        }
        auto plan = std::make_shared<AddPlan>(
            PlanAdd(paths, extensions, suffix, HasResultRecord, [generation, mine] { return generation->load() != mine; }));
        if (generation->load() != mine) co_return;
        dispatcher.TryEnqueue([weak, plan, paths = std::move(paths), generation, mine, append] {
            auto self = weak.get();
            if (!self || generation->load() != mine) return;
            self->m_scanning = false;
            self->RunStatusText().Text(L"");
            auto const open = [self, plan, paths, append] {
                self->ApplyPlan(std::move(*plan), paths, append);
                self->NextAdd();
            };
            bool const nothing = plan->files.empty() && plan->skipped.empty(); // the list stays (results that are left out replace it too)
            if (append || self->PictureRun() || self->AnyRentedKept() || nothing) open(); // then nothing is replaced
            else self->BeforeTouchLoss({.replaces = true}, open);
        });
    }

    void MainWindow::NextAdd()
    {
        if (m_addsWaiting.empty()) return;
        std::vector<std::wstring> paths = std::move(m_addsWaiting.front());
        m_addsWaiting.pop_front();
        AddPaths(std::move(paths), true);
    }

    void MainWindow::ApplyPlan(AddPlan&& plan, std::vector<std::wstring> const& paths, bool append)
    {
        // At most one message: why nothing was added, or what was left out.
        if (plan.files.empty() && plan.skipped.empty())
        {
            if (plan.hadFolder && paths.size() == 1) ShowMessage(StrF(L"MsgNoImagesInFolder", {FileName(paths.front())}), InfoBarSeverity::Warning);
            else if (plan.notImages.size() == 1 && paths.size() == 1) ShowMessage(StrF(L"MsgNotImageOne", {FileName(plan.notImages.front())}), InfoBarSeverity::Warning);
            else if (plan.missing.size() == 1 && paths.size() == 1) ShowMessage(StrF(L"MsgMissingOne", {plan.missing.front()}), InfoBarSeverity::Warning);
            else ShowMessage(Str(L"MsgNothingToOpen"), InfoBarSeverity::Warning);
            return;
        }
        if (plan.files.empty() && plan.hadFolder && paths.size() == 1)
            ShowMessage(StrF(L"MsgOnlyResultsInFolder", {FileName(paths.front())}), InfoBarSeverity::Informational);
        else if (plan.notImages.size() == 1)
            ShowMessage(StrF(L"MsgNotImageOne", {FileName(plan.notImages.front())}), InfoBarSeverity::Warning);
        else if (plan.notImages.size() > 1)
            ShowMessage(StrF(L"MsgNotImagesMany", {std::to_wstring(plan.notImages.size())}), InfoBarSeverity::Warning);
        else if (plan.missing.size() == 1)
            ShowMessage(StrF(L"MsgMissingOne", {plan.missing.front()}), InfoBarSeverity::Warning);
        else if (plan.missing.size() > 1)
            ShowMessage(StrF(L"MsgMissingMany", {std::to_wstring(plan.missing.size())}), InfoBarSeverity::Warning);
        else
            MessageBar().IsOpen(false);

        // Tree copies found beside their sources were not scanned: said in the status line, ahead of the estimate,
        // until the next add or run.
        m_scanNote.clear();
        m_runNote.clear();
        if (!plan.copies.empty())
            m_scanNote = plan.copies.size() == 1 ? std::wstring(StrF(L"StatusCopyLeftOut", {FileName(plan.copies.front())}))
                                                 : std::wstring(StrF(L"StatusCopiesLeftOut", {std::to_wstring(plan.copies.size())}));
        bool const replacing = !PictureRun() && !append && !AnyRentedKept(); // paid results that are not saved stay
        auto added = m_queue.Add(std::move(plan), !replacing);
#if SRUP_WINDOW_TESTS
        if (GetEnvironmentVariableW(L"SRUP_TEST_PASTED", nullptr, 0)) // as if they had been pasted: a test leaves the user's clipboard alone
            for (uint64_t id : added) m_pastedPaths.insert(m_queue.Find(id)->path);
#endif
        for (uint64_t id : added)
            if (QueueItem* item = m_queue.Find(id); item && m_pastedPaths.count(item->path)) item->pasted = true;
        if (replacing)
        {
            ClosePlayer();
            m_videoSources.clear();
            StopPreview();
            StopColoring();
            m_work.clear(); // the tiles of the files replaced
            ForgetTouches();
            ForgetSizes();
            m_current = 0;
        }
        ProbeVideos(); // the videos added are read; those kept get their frame sources back
        RefreshQueueRows();
        if (m_current == 0 && !m_queue.Items().empty()) NewPicture(); // files that join a queue leave the picture shown as it is
        // The first of the files opened: a video whose job runs or waits to go on stays before them.
        if (replacing) ShowItem(!added.empty() ? added.front() : m_queue.Items().empty() ? 0 : m_queue.Items().front().id);
        else if (m_current == 0 && !added.empty()) ShowItem(added.front()); // joined an empty queue
        UpdateQueueSummary();
        UpdateRunEstimate();
        LoadForFiles();
        if (m_remoteRunning) JoinRemote(added);
    }

    void MainWindow::OnIncludeSkippedClick(IInspectable const&, RoutedEventArgs const&)
    {
        auto added = m_queue.IncludeSkipped();
        RefreshQueueRows();
        if (m_current == 0 && !added.empty()) NewPicture();
        if (m_current == 0 && !added.empty()) ShowItem(added.front());
        UpdateQueueSummary();
        LoadForFiles();
        if (m_remoteRunning) JoinRemote(added);
    }

    // ---- the queue list ----------------------------------------------------------------------------------------

    hstring MainWindow::StateText(QueueItem const& item) const
    {
        if (item.viewOnly) return Str(L"QueueStateResult");
        if (item.kind == ItemKind::Video)
            if (hstring video = VideoStateText(item); !video.empty()) return video;
        if (auto const remote = m_remoteItems.find(item.id);
            remote != m_remoteItems.end() && (item.state == ItemState::Waiting || item.state == ItemState::Running))
        {
            RemoteItem const& r = remote->second; // on the rented GPU, or on its way (MainWindow.Remote.cpp)
            std::wstring const percent = std::to_wstring(r.total > 0 ? std::clamp<int64_t>(r.done * 100 / r.total, 0, 100) : 0);
            switch (r.stage)
            {
            case RemoteItem::Stage::Waiting: return Str(L"QueueStateWaiting");
            case RemoteItem::Stage::Uploading: return StrF(L"RemoteRowUploading", {percent});
            case RemoteItem::Stage::Queued: return Str(L"RemoteRowQueued");
            case RemoteItem::Stage::Running: return StrF(m_split ? L"SplitRowTile" : L"QueueStateTile", {std::to_wstring(r.done), std::to_wstring(r.total)});
            case RemoteItem::Stage::Downloading: return StrF(L"RemoteRowDownloading", {percent});
            case RemoteItem::Stage::Importing: return Str(L"QueueStateSaving");
            }
        }
        switch (item.state)
        {
        case ItemState::Waiting: return Str(L"QueueStateWaiting");
        case ItemState::Decoding:
            if (auto const w = m_work.find(item.id); w != m_work.end() && w->second.earlier && w->second.earlier->pass > 0)
                return StrF(L"QueueStatePass", {std::to_wstring(w->second.earlier->pass), std::to_wstring(w->second.earlier->passes)});
            return Str(L"QueueStateDecoding");
        case ItemState::Decoded: return Str(L"QueueStateDecoded");
        case ItemState::Running:
            if (ColorRun const* c = PassOf(item.id); c && (item.tileDone == 0 || item.tileDone == item.tileCount))
            {
                Adapters::Entry const* const adapter = m_adapters->Find(c->adapter);
                return Str(adapter && adapter->info.kind == SRUP_ADAPTER_TONE      ? L"QueueStateTones"
                           : adapter && adapter->info.kind == SRUP_ADAPTER_RESTORE ? L"QueueStateRestoring"
                                                                                   : L"QueueStateColoring");
            }
            if (ColorRun const* c = ColoringOf(item.id))
                return c->done < 1 ? Str(L"QueueStateColoring") : StrF(L"QueueStateColoringTile", {std::to_wstring(c->done - 1), std::to_wstring(c->total - 1)});
            if (item.tileCount == 1) return Str(L"QueueStateUpscaling");
            return StrF(L"QueueStateTile", {std::to_wstring(item.tileDone), std::to_wstring(item.tileCount)});
        case ItemState::Saving: return Str(L"QueueStateSaving");
        case ItemState::Saved:
        {
            auto const dropped = m_dropped.find(item.id);
            bool const restored = dropped != m_dropped.end() && SamePath(dropped->second.path, item.outputPath);
            hstring state = Str(item.doneEarlier ? L"QueueStateDoneEarlier" : restored ? L"QueueStateRestored" : L"QueueStateSaved");
            if (!item.detail.empty()) state = StrF(L"QueueStateWithNote", {std::wstring(state), item.detail}); // Auto: "1152 x 768, faithful"
            return item.error.empty() ? state : StrF(L"QueueStateWithNote", {std::wstring(state), item.error}); // a sidecar not copied
        }
        case ItemState::Finished: return Str(L"QueueStateFinished");
        case ItemState::Failed: return StrF(L"QueueStateFailed", {item.error});
        case ItemState::Cancelled: return Str(L"QueueStateCancelled");
        case ItemState::Skipped: return hstring(item.error); // "Skipped: too small for 512"
        }
        return {};
    }

    // Rebuilds the rows from the queue in one change, keeping the row objects of files already listed.
    void MainWindow::RefreshQueueRows()
    {
        std::vector<IInspectable> rows;
        std::unordered_map<uint64_t, SRUpscale::QueueRow> byId;
        rows.reserve(m_queue.Items().size());
        for (auto const& item : m_queue.Items())
        {
            SRUpscale::QueueRow row{nullptr};
            if (auto it = m_rowById.find(item.id); it != m_rowById.end()) row = it->second;
            else row = make<QueueRow>(item.id, hstring(FileName(item.path)), hstring(item.relativeDir));
            row.StateText(StateText(item));
            row.Resumable(item.kind == ItemKind::Video && item.state == ItemState::Paused);
            byId.emplace(item.id, row);
            rows.push_back(row);
        }
        m_rowById = std::move(byId);
        ApplyPaneGroupRule();
        m_selectingRow = true;
        m_rows.ReplaceAll(rows);
        for (uint32_t i = 0; i < m_rows.Size(); ++i)
            if (m_rows.GetAt(i).as<SRUpscale::QueueRow>().Id() == m_current) QueueList().SelectedIndex(static_cast<int32_t>(i));
        m_selectingRow = false;
    }

    // "Queue: 12 files, 1 done, 5 earlier results skipped". A single file is a queue of one with the list hidden.
    void MainWindow::UpdateQueueSummary()
    {
        UpdateUpscaleUi(); // Upscale is available when the queue has a file to upscale
        size_t const n = m_queue.Items().size();
        size_t const done = m_queue.CountIn(ItemState::Saved);
        size_t const skipped = m_queue.Skipped().size();
        std::wstring text = n == 1 ? std::wstring(Str(L"QueueFilesOne")) : std::wstring(StrF(L"QueueFilesMany", {std::to_wstring(n)}));
        if (done > 0) text += StrF(L"QueueDone", {std::to_wstring(done)});
        if (size_t const tooSmall = m_queue.CountIn(ItemState::Skipped); tooSmall > 0) text += StrF(L"QueueTooSmall", {std::to_wstring(tooSmall)});
        if (skipped == 1) text += Str(L"QueueSkippedOne");
        else if (skipped > 1) text += StrF(L"QueueSkippedMany", {std::to_wstring(skipped)});
        QueueSummaryText().Text(text);
        IncludeSkippedButton().Visibility(skipped > 0 ? Visibility::Visible : Visibility::Collapsed);
        // A single video with a job is listed too: its row has Continue and Discard.
        bool const videoJob = std::any_of(m_queue.Items().begin(), m_queue.Items().end(),
                                          [](QueueItem const& q) { return q.kind == ItemKind::Video && !q.video.jobFile.empty(); });
        QueuePanel().Visibility(n > 1 || skipped > 0 || videoJob ? Visibility::Visible : Visibility::Collapsed);
        EmptyHint().Visibility(n == 0 ? Visibility::Visible : Visibility::Collapsed);
        ApplyPaneGroupRule(); // the Stills and Videos groups follow the kinds of item in the queue
    }

    uint64_t MainWindow::SelectedItemId()
    {
        if (auto row = QueueList().SelectedItem().try_as<SRUpscale::QueueRow>()) return row.Id();
        return 0;
    }

    void MainWindow::OnQueueSelectionChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_selectingRow) return;
        uint64_t id = SelectedItemId();
        if (id != 0 && id != m_current) ShowItem(id);
    }

    // The queue menu, as native context menus behave:
    // - A right-click opens it where the button is released, wherever the mouse moved while the button was down (the
    //   system's right-tap gesture gives up after a small movement). It acts on the row under the pointer, which is
    //   selected first; opened below the rows it offers only Clear all.
    // - A right-click while the menu is open closes it and opens it again where the new click landed.
    // - The menu key, Shift+F10 and a touch long-press come through ContextRequested.

    MenuFlyout MainWindow::QueueMenu()
    {
        return QueueList().Resources().Lookup(box_value(L"QueueRowMenu")).as<MenuFlyout>();
    }

    ListViewItem MainWindow::QueueRowAt(Windows::Foundation::Point windowPoint)
    {
        for (auto const& element : Media::VisualTreeHelper::FindElementsInHostCoordinates(windowPoint, QueueList()))
            if (auto row = element.try_as<ListViewItem>()) return row;
        return nullptr;
    }

    void MainWindow::ShowQueueMenu(ListViewItem const& row, Windows::Foundation::Point const* at, bool retry)
    {
        m_menuShownAt = GetTickCount64();
        m_menuRow = row;
        m_menuHasPoint = at != nullptr;
        if (at) m_menuPoint = *at;
        auto menu = QueueMenu();
        if (menu.IsOpen())
        {
            // Close the open menu first; it opens again at the new place once it has closed (OnQueueMenuClosed).
            m_reopenMenu = true;
            menu.Hide();
            return;
        }
        if (m_menuAwaitingOpen && GetTickCount64() - m_menuRequestedAt > 1000)
        {
            // An earlier request never opened and never closed; start over.
            menu.Hide();
        }
        m_menuAwaitingOpen = true;
        m_menuRequestedAt = GetTickCount64();
        if (!retry) m_menuRetried = false;
        m_menuItemId = 0;
        if (row)
        {
            QueueList().SelectedItem(QueueList().ItemFromContainer(row));
            m_menuItemId = SelectedItemId();
        }
        if (at)
        {
            Primitives::FlyoutShowOptions options;
            options.Position(*at);
            menu.ShowAt(QueueList(), options);
        }
        else
        {
            menu.ShowAt(row ? row.as<FrameworkElement>() : QueueList().as<FrameworkElement>());
        }
    }

    void MainWindow::OnQueueMenuOpened()
    {
        m_menuAwaitingOpen = false;
        FixPopupCursor();
        // Once more after the pop-up has been shown and laid out.
        DispatcherQueue().TryEnqueue(Microsoft::UI::Dispatching::DispatcherQueuePriority::Low, [weak = get_weak()] {
            if (auto self = weak.get()) self->FixPopupCursor();
        });
    }

    // Opens the menu again after it closed: at a new place when a right-click landed while it was open, or once more
    // at the same place when it closed before it ever opened (a scroll still settling can cancel a menu being opened).
    void MainWindow::OnQueueMenuClosed()
    {
        bool const reopen = std::exchange(m_reopenMenu, false);
        bool const retry = !reopen && m_menuAwaitingOpen && !m_menuRetried;
        m_menuAwaitingOpen = false;
        if (!reopen && !retry) return;
        if (retry) m_menuRetried = true;
        auto row = m_menuRow;
        auto point = m_menuPoint;
        bool const hasPoint = m_menuHasPoint;
        // Opened from the dispatcher so the closing menu has finished before it opens again.
        DispatcherQueue().TryEnqueue([weak = get_weak(), row, point, hasPoint, retry] {
            if (auto self = weak.get()) self->ShowQueueMenu(row, hasPoint ? &point : nullptr, retry);
        });
    }

    // The right button's release comes as PointerReleased, or as PointerMoved when another button is still held down
    // at that moment (a mouse utility holding a button while it scrolls, for example): XAML reports a second button's
    // press and release as movement with a button change.
    void MainWindow::OnQueuePointerMoved(IInspectable const& sender, Input::PointerRoutedEventArgs const& e)
    {
        if (e.GetCurrentPoint(nullptr).Properties().PointerUpdateKind() == Microsoft::UI::Input::PointerUpdateKind::RightButtonReleased)
            OnQueuePointerReleased(sender, e);
    }

    void MainWindow::OnQueuePointerReleased(IInspectable const&, Input::PointerRoutedEventArgs const& e)
    {
        auto point = e.GetCurrentPoint(nullptr);
        if (point.Properties().PointerUpdateKind() != Microsoft::UI::Input::PointerUpdateKind::RightButtonReleased) return;
        e.Handled(true);
        auto local = e.GetCurrentPoint(QueueList()).Position();
        ShowQueueMenu(QueueRowAt(point.Position()), &local);
    }

    void MainWindow::OnQueueContextRequested(IInspectable const&, Input::ContextRequestedEventArgs const& e)
    {
        e.Handled(true);
        if (GetTickCount64() - m_menuShownAt < 500) return; // the same right-click, already answered on release
        Windows::Foundation::Point at{};
        if (e.TryGetPosition(nullptr, at))
        {
            Windows::Foundation::Point local{};
            e.TryGetPosition(QueueList(), local);
            ShowQueueMenu(QueueRowAt(at), &local);
            return;
        }
        // From the keyboard: the focused row, else the selected one.
        ListViewItem row{nullptr};
        for (auto element = Input::FocusManager::GetFocusedElement(Content().XamlRoot()).try_as<DependencyObject>(); element && !row;
             element = Media::VisualTreeHelper::GetParent(element))
            row = element.try_as<ListViewItem>();
        if (!row && QueueList().SelectedIndex() >= 0)
            row = QueueList().ContainerFromIndex(QueueList().SelectedIndex()).try_as<ListViewItem>();
        ShowQueueMenu(row, nullptr);
    }

    void MainWindow::OnQueueMenuOpening(IInspectable const& sender, IInspectable const&)
    {
        auto items = sender.as<MenuFlyout>().Items();
        QueueItem* item = m_queue.Find(m_menuItemId);
        auto busy = [this](QueueItem const& q) {
            // One on a rented GPU can be taken out of the run until its result is here (RemoteLetsGo).
            if (auto const r = m_remoteItems.find(q.id); r != m_remoteItems.end()) return r->second.stage == RemoteItem::Stage::Importing;
            return q.state == ItemState::Decoding || q.state == ItemState::Running || q.state == ItemState::Saving;
        };
        items.GetAt(0).as<MenuFlyoutItem>().IsEnabled(item && item->state == ItemState::Saved && !item->outputPath.empty());
        // A paused video keeps its row (Queue::Remove): its job is discarded or continued, not dropped from the list.
        items.GetAt(1).as<MenuFlyoutItem>().IsEnabled(item && !busy(*item) && !(item->kind == ItemKind::Video && item->state == ItemState::Paused));
        auto const& all = m_queue.Items();
        items.GetAt(2).as<MenuFlyoutItem>().IsEnabled(!m_queue.Skipped().empty() ||
                                                      std::any_of(all.begin(), all.end(), [&](QueueItem const& q) { return !busy(q); }));
        // A video job: Continue when it is paused, Discard when it is not running.
        bool const video = item && item->kind == ItemKind::Video;
        bool const running = video && (item->state == ItemState::Running || (m_videoJob && m_videoItem == item->id && m_videoJob->State() == VideoJobState::Running));
        items.GetAt(3).Visibility(video && item->state == ItemState::Paused ? Visibility::Visible : Visibility::Collapsed);
        items.GetAt(4).Visibility(video && !item->video.jobFile.empty() && !running ? Visibility::Visible : Visibility::Collapsed);
        // A finished video that ended a fragmented MP4: its rewrite as a standard MP4, also after the offer is gone.
        bool const rewrite = video && OffersRewrite(*item, GetFileAttributesW(item->outputPath.c_str()) != INVALID_FILE_ATTRIBUTES);
        items.GetAt(5).Visibility(rewrite ? Visibility::Visible : Visibility::Collapsed);
    }

    void MainWindow::OnQueueKeyDown(IInspectable const&, Input::KeyRoutedEventArgs const& e)
    {
        if (e.Key() != Windows::System::VirtualKey::Delete) return;
        uint64_t id = SelectedItemId();
        if (id != 0) RemoveItem(id);
        e.Handled(true);
    }

    void MainWindow::OnQueueRemoveClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_menuItemId != 0) RemoveItem(m_menuItemId);
    }

    // Empties the queue. During a run the files in progress stay; everything else goes.
    void MainWindow::OnQueueClearClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (UnsavedHere() > 0) AskToClear();
        else ClearAll();
    }

    void MainWindow::ClearAll()
    {
        ClearThese(IdsToClear(), false);
    }

    // Those in progress now stay, also when they are done before a question is answered: it does not name them.
    std::vector<uint64_t> MainWindow::IdsToClear()
    {
        std::vector<uint64_t> ids;
        for (QueueItem const& item : m_queue.Items())
            if (m_remoteItems.count(item.id) || (item.state != ItemState::Decoding && item.state != ItemState::Running && item.state != ItemState::Saving))
                ids.push_back(item.id); // of a rented run too, as long as its result is not here (RemoteLetsGo)
        return ids;
    }

    void MainWindow::ClearThese(std::vector<uint64_t> ids, bool asked)
    {
        if (std::vector<uint64_t> paid = PaidToRemove(ids); !paid.empty()) AskToRemove(std::move(ids), std::move(paid), true, asked);
        else RemoveAfterTouch(std::move(ids), {}, true, asked);
    }

    // The last question before `ids` go, unless it was asked already.
    void MainWindow::RemoveAfterTouch(std::vector<uint64_t> ids, std::vector<uint64_t> paid, bool clear, bool asked)
    {
        if (ids.empty() && !clear) return;
        TouchLoss loss;
        if (!clear) loss.only = ids.front();
        auto const remove = [this, ids = std::move(ids), paid = std::move(paid), clear] {
            if (clear) ClearQueue(ids, paid);
            else RemoveNow(ids.front(), paid);
        };
        if (asked) remove();
        else BeforeTouchLoss(loss, remove);
    }

    // ---- results that are only in memory ("Done, not saved") -------------------------------------------------------

    // Made on this PC and still held: another scale or creativity lets the tiles go (DropStaleJobs), and the row still says "Done".
    // Those from a rented GPU have their own questions (HeldPaid).
    size_t MainWindow::UnsavedHere() const
    {
        return static_cast<size_t>(std::count_if(m_queue.Items().begin(), m_queue.Items().end(), [this](QueueItem const& q) {
            auto const it = m_work.find(q.id);
            bool const done = q.state == ItemState::Finished || q.state == ItemState::Failed; // the latter: when it could not be written
            if (it == m_work.end() || HeldPaid(q.id)) return false;
            auto const whole = [](Version const& v) { return v.job && v.job->TilesDone() == v.job->Grid().tile_count; };
            // The row is that of the upscale without Ultra: whether that one has a file says nothing of this one.
            auto const ultra = m_ultraUnsaved.find(q.id);
            auto const lost = [&](Version const& v) { return v.key == ultra->second && whole(v); };
            if (ultra != m_ultraUnsaved.end() && (lost(it->second) || std::any_of(it->second.kept.begin(), it->second.kept.end(), lost))) return true;
            if (!done) return false;
            return whole(it->second) || std::any_of(it->second.kept.begin(), it->second.kept.end(), whole);
        }));
    }

    fire_and_forget MainWindow::AskToClear()
    {
        auto strong = get_strong();
        try
        {
            std::vector<uint64_t> ids = IdsToClear();
            // Touch-ups that would be lost with them are in the same question.
            std::wstring const touched = Ctx().settings.Silenced(kTouchLossQuestion) ? L"" : TouchesAtRisk({});
            ContentDialog const dialog = MakeRemoteDialog(Str(L"UnsavedTitle"), {});
            TextBlock text;
            text.Text(touched.empty() ? StrF(L"UnsavedClearText", {std::to_wstring(UnsavedHere())})
                                      : StrF(L"UnsavedClearTouchText", {std::to_wstring(UnsavedHere()), touched}));
            text.TextWrapping(TextWrapping::Wrap);
            dialog.Content(text);
            dialog.PrimaryButtonText(Str(L"UnsavedClearYes"));
            dialog.CloseButtonText(Str(L"CancelButtonText"));
            if (co_await dialog.ShowAsync() == ContentDialogResult::Primary && !m_closing) ClearThese(std::move(ids), true);
        }
        catch (...) // another dialog is open: as Cancel
        {
        }
    }

    // The X, or Alt+F4. A message box: it answers at once, so closing goes on as it would have.
    bool MainWindow::AgreedToLoseUnsaved()
    {
        if (m_closeDecided || m_closeAnyway || GetSystemMetrics(SM_SHUTTINGDOWN)) return true;
        size_t const count = UnsavedHere();
        if (!count) return true;
        std::wstring const touched = Ctx().settings.Silenced(kTouchLossQuestion) ? L"" : TouchesAtRisk({.closing = true});
        hstring const text = touched.empty() ? StrF(L"UnsavedCloseText", {std::to_wstring(count)})
                                             : StrF(L"UnsavedCloseTouchText", {std::to_wstring(count), touched});
        hstring const title = Str(L"UnsavedTitle");
        if (MessageBoxW(m_hwnd, text.c_str(), title.c_str(), MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2) != IDYES) return false;
        m_closeAnyway = true; // MayClose does not ask again
        m_closeLoses = count; // nor RequestClose, for these
        return true;
    }

    void MainWindow::ClearQueue(std::vector<uint64_t> const& ids, std::vector<uint64_t> const& agreedPaid)
    {
        std::vector<uint64_t> keep = PaidToRemove(ids); // come since the question
        std::erase_if(keep, [&](uint64_t id) { return std::find(agreedPaid.begin(), agreedPaid.end(), id) != agreedPaid.end(); });
        for (auto it = ids.rbegin(); it != ids.rend(); ++it) // from the end: the queue moves up all that come after one removed
            if (uint64_t const id = *it; std::find(keep.begin(), keep.end(), id) == keep.end() && RemoteLetsGo(id) && m_queue.Remove(id))
            {
                m_pipeline.Removed(id);
                ForgetSize(id);
                if (id == m_previewItem) StopPreview();
                StopColoringOf(id);
                m_work.erase(id);
                ForgetTouch(id);
                if (id == m_playerItem) ClosePlayer();
                m_videoSources.erase(id);
            }
        if (m_queue.Items().empty()) m_queue.Clear(); // also forgets the skipped files
        if (!m_queue.Find(m_current)) m_redrawnShown = nullptr; // (ShowItem cannot see that it is another photo)
        if (!m_queue.Find(m_current)) m_current = m_queue.Items().empty() ? 0 : m_queue.Items().front().id;
        RefreshQueueRows();
        ShowItem(m_current);
        UpdateQueueSummary();
        MessageBar().IsOpen(false);
        if (std::any_of(m_queue.Items().begin(), m_queue.Items().end(), PausedVideo)) ShowMessage(Str(L"MsgVideoJobStays"), InfoBarSeverity::Informational);
        RemoteHeldChanged();
        FocusQueue();
    }

    // The list has the focus after a removal, or the picture where the list is hidden (one file).
    void MainWindow::FocusQueue()
    {
        if (QueuePanel().Visibility() == Visibility::Visible) QueueList().Focus(FocusState::Keyboard);
        else ViewerPanel().Focus(FocusState::Programmatic);
    }

    void MainWindow::RemoveItem(uint64_t id)
    {
        if (std::vector<uint64_t> paid = PaidToRemove({id}); !paid.empty()) AskToRemove({id}, std::move(paid), false, false);
        else RemoveAfterTouch({id}, {}, false, false);
    }

    void MainWindow::RemoveNow(uint64_t id, std::vector<uint64_t> const& agreedPaid)
    {
        if (std::find(agreedPaid.begin(), agreedPaid.end(), id) == agreedPaid.end() && !PaidToRemove({id}).empty()) return RemoveItem(id); // come since the question
        auto const& items = m_queue.Items();
        auto it = std::find_if(items.begin(), items.end(), [&](QueueItem const& q) { return q.id == id; });
        if (it == items.end()) return;
        if (PausedVideo(*it))
        {
            ShowMessage(Str(L"MsgVideoJobStays"), InfoBarSeverity::Informational);
            return;
        }
        size_t const index = static_cast<size_t>(it - items.begin());
        if (!RemoteLetsGo(id)) return;   // its result has come from the rented GPU and is being saved
        if (!m_queue.Remove(id)) return; // a file in progress stays until it finishes or is cancelled
        m_pipeline.Removed(id);
        ForgetSize(id);
        if (id == m_previewItem) StopPreview();
        StopColoringOf(id);
        m_work.erase(id);
        ForgetTouch(id);
        if (id == m_playerItem) ClosePlayer();
        m_videoSources.erase(id);
        if (m_current == id)
        {
            m_redrawnShown = nullptr; // (ShowItem cannot see that it is another photo)
            m_current = 0;
            if (!items.empty()) m_current = items[std::min(index, items.size() - 1)].id; // the next row, or the new last
        }
        RefreshQueueRows();
        ShowItem(m_current);
        UpdateQueueSummary();
        RemoteHeldChanged();
        FocusQueue();
    }

    // Explorer opens the result's folder with the result selected.
    void MainWindow::OnQueueShowInFolderClick(IInspectable const&, RoutedEventArgs const&)
    {
        QueueItem* item = m_queue.Find(m_menuItemId);
        if (!item || item->outputPath.empty()) return;
        if (PIDLIST_ABSOLUTE pidl = ILCreateFromPathW(item->outputPath.c_str()))
        {
            SHOpenFolderAndSelectItems(pidl, 0, nullptr, 0);
            ILFree(pidl);
        }
    }

    // ---- the current file --------------------------------------------------------------------------------------

    // Shows a queue item in the viewer (the viewer itself is milestone 3): its name and sizes, read on the thread pool.
    void MainWindow::ShowItem(uint64_t id)
    {
        uint64_t const previous = m_current;
        if (previous != id) // a stroke, a slider or a number that is still under way belongs to the photo before
        {
            LeaveStroke();
            TakeMoving();
        }
        m_current = id;
        if (previous != id)
        {
            if (QueueItem const* p = m_queue.Find(previous); p && p->video.probed) m_videoSources.erase(previous); // its files are closed
            m_unmeasured = 0;
            if (previous == m_previewItem) StopPreview();
            ClearTouchView();
            StopColoring([previous](ColorRun const& c) { return c.item == previous && c.waiters.empty(); }); // as a preview
            if (!RedrawWaited(previous)) StopRedraw(previous);
            m_redrawnShown = nullptr; // of the "after" side, which is another now
            m_laid.clear();
            ReleaseWork(previous);
            FreeUnseenWork();
        }
        OpenHistory(id);
        QueueItem* item = m_queue.Find(id);
        UpdateVideoUi();
        UpdateSmallFacesUi();
        UpdateTouchUi();
        if (m_playerItem != 0 && (!item || id != m_playerItem)) ClosePlayer();
        if (!item)
        {
            m_current = 0;
            UpdateSizesText();
            LoadViewerImage(0);
            UpdateTouchUi();
            return;
        }
        if (auto row = m_rowById.find(id); row != m_rowById.end() && QueueList().SelectedItem() != row->second)
        {
            m_selectingRow = true;
            QueueList().SelectedItem(row->second);
            m_selectingRow = false;
        }
        if (item->kind == ItemKind::Video)
        {
            OpenPlayer(id);
            return;
        }
        UpdateSizesText();
        LoadViewerImage(id);
        if (m_sizeById.count(id)) return;
        auto weak = get_weak();
        auto dispatcher = DispatcherQueue();
        std::wstring path = item->path;
        [](std::wstring path, uint64_t id, weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher) -> fire_and_forget {
            co_await resume_background();
            PixelSize size = ReadImageSize(path);
            dispatcher.TryEnqueue([weak, id, size] {
                auto self = weak.get();
                if (!self) return;
                self->m_sizeById[id] = size;
                if (self->m_current == id) self->UpdateSizesText(), self->UpdateSmallFacesUi();
            });
        }(std::move(path), id, weak, dispatcher);
    }

    // The viewer's size line and the pre-resize result line in the options pane, for the current file.
    void MainWindow::UpdateSizesText()
    {
        ChainResult(m_current);
        UpdateViewerGeometry();
        UpdateSeedUsed();
        QueueItem* item = m_queue.Find(m_current);
        UpscaleOptions const o = InEffect(m_current);
        if (!item)
        {
            ViewerSizeText().Text(L"");
            ResizeResultText().Text(o.resize.mode == ResizeMode::None || o.resize.mode == ResizeMode::TrueSize ? L"" : Str(L"ResizeResultNoImage"));
            ShowTrueSize(nullptr, {}, {});
            return;
        }
        std::wstring const name = FileName(item->path);
        auto known = m_sizeById.find(m_current);
        if (known == m_sizeById.end())
        {
            ViewerSizeText().Text(name);
            ShowTrueSize(item, {}, {}); // the box is of no other photo
            return;
        }
        PixelSize const src = known->second;
        if (src.w == 0)
        {
            // A video that cannot be read says why on its row.
            ViewerSizeText().Text(item->kind == ItemKind::Video ? hstring(name) : StrF(L"ViewerUnreadable", {name}));
            ShowTrueSize(item, {}, {});
            ResizeResultText().Text(L"");
            return;
        }
        if (item->viewOnly)
        {
            ViewerSizeText().Text(StrF(L"ViewerSizeResult", {name, std::to_wstring(src.w), std::to_wstring(src.h)}));
            ShowTrueSize(item, {}, {});
            ResizeResultText().Text(L"");
            UpdateRunEstimate();
            return;
        }
        // Auto: once the picture is prepared, its measured plan (the recipe depends on its pixels).
        InputPlan plan = PlanFor(m_current, src, StillOptions(m_current));
        if (auto w = m_work.find(m_current); w != m_work.end() && w->second.automatic && w->second.key == JobKey()) plan = w->second.plan;
        PixelSize const in = plan.automatic ? plan.input : PreResize(src, StillOptions(m_current).resize); // (of the first of several passes)
        PixelSize out = plan.result;
        // A video with processed frames: the output's size, at which its stills are shown too (MainWindow.Player.cpp).
        bool const videoOutput = item->kind == ItemKind::Video && (item->video.outWidth > 0 || (m_player && m_playerItem == m_current && m_player->AfterInfo()));
        if (item->kind == ItemKind::Video && item->video.outWidth > 0) out = {uint32_t(item->video.outWidth), uint32_t(item->video.outHeight)};
        else if (videoOutput) out = {uint32_t(m_player->AfterInfo()->width), uint32_t(m_player->AfterInfo()->height)};
        auto dim = [](PixelSize p) { return std::to_wstring(p.w) + L" x " + std::to_wstring(p.h); };
        // Auto: a picture too small for the minimum tier has no result size.
        hstring sizes = plan.skipped ? StrF(L"ViewerSizeSkipped", {name, std::to_wstring(src.w), std::to_wstring(src.h)})
                                     : StrF(L"ViewerSizes", {name, std::to_wstring(src.w), std::to_wstring(src.h), std::to_wstring(out.w), std::to_wstring(out.h)});
        if (PixelSize const back = item->kind == ItemKind::Picture ? SavedSize(plan, src, o) : PixelSize{}; back.w && (back != out || o.output.mode == OutputMode::Original))
        {
            sizes = StrF(L"ViewerSizesBack", {std::wstring(sizes), std::to_wstring(back.w), std::to_wstring(back.h)});
        }
        if (ShownOfResult() < 1 && !videoOutput) sizes = StrF(L"ViewerReduced", {sizes, std::to_wstring(std::lround(ShownOfResult() * 100))});
        // A video whose size cannot be made: no output size to name.
        if (item->kind == ItemKind::Video && !videoOutput && item->video.probed)
            sizes = StrF(L"ViewerSizesVideoUnavailable", {name, std::to_wstring(src.w), std::to_wstring(src.h), std::wstring(VideoModeLabel(item->video.mode))});
        if (item->kind == ItemKind::Video)
            if (std::wstring const model = VideoModelName(item->video); !model.empty()) sizes = StrF(L"ViewerSizesModel", {std::wstring(sizes), model});
        ViewerSizeText().Text(sizes);
        ShowTrueSize(item, src, plan);
        if (o.resize.mode == ResizeMode::None || o.resize.mode == ResizeMode::TrueSize) ResizeResultText().Text(L"");
        else if (plan.automatic)
        {
            // "Crop 1650 x 1100, into the model 896 x 597, result 1152 x 768" (or why it is skipped).
            CropBox const& c = plan.placement.crop;
            ResizeResultText().Text(plan.skipped ? StrF(L"SkippedTooSmall", {std::to_wstring(plan.placement.tier)})
                                                 : StrF(L"ResizeResultAuto", {std::to_wstring(c.width) + L" x " + std::to_wstring(c.height), dim(in), dim(out)}));
        }
        else if (in == src) ResizeResultText().Text(StrF(L"ResizeResultUnchanged", {dim(src), dim(out)}));
        else ResizeResultText().Text(StrF(L"ResizeResult", {dim(src), dim(in), dim(out)}));
        UpdateRunEstimate();
    }
}
