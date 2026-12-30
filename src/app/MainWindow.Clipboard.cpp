// Copy and paste of pictures (UI design 9): Ctrl+C puts the shown result on the clipboard as a picture, Ctrl+V adds
// a pasted picture (not a file) as a new queue item. Files copied in Explorer are pasted like a drop (MainWindow.Queue.cpp).
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"

#include <winrt/Windows.Graphics.Imaging.h>
#include <winrt/Windows.Storage.Streams.h>

#include <filesystem>

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace Windows::ApplicationModel::DataTransfer;
using namespace Windows::Graphics::Imaging;
using namespace Windows::Storage;
using namespace Windows::Storage::Streams;

namespace winrt::SRUpscale::implementation
{
    using namespace srup_app;

    namespace
    {
        // Puts a PNG stream on the clipboard as a picture, under both the standard bitmap format and "PNG" (which
        // browsers and office programs prefer), and keeps it there after the application closes.
        void PutPicture(IRandomAccessStream const& png, StorageFile const& file)
        {
            DataPackage package;
            package.RequestedOperation(DataPackageOperation::Copy);
            auto reference = file ? RandomAccessStreamReference::CreateFromFile(file) : RandomAccessStreamReference::CreateFromStream(png);
            package.SetBitmap(reference);
            package.SetData(L"PNG", winrt::box_value(reference));
            if (file) package.SetStorageItems({file});
            Clipboard::SetContent(package);
            Clipboard::Flush();
        }
    }

    void MainWindow::OnAcceleratorCopy(Input::KeyboardAccelerator const&, Input::KeyboardAcceleratorInvokedEventArgs const& e)
    {
        // Text being edited keeps its own Ctrl+C.
        if (Input::FocusManager::GetFocusedElement(Content().XamlRoot()).try_as<TextBox>()) return;
        e.Handled(true);
        CopyResult();
    }

    fire_and_forget MainWindow::CopyResult()
    {
        TakeMoving();
        QueueItem const* item = m_queue.Find(m_current);
        if (!item) co_return;
        auto weak = get_weak();

        // A colour adapter's colours may have to be made first (seconds on the card, with progress and Cancel).
        if (CanSaveCurrent() && (NeedsPass(m_current) || NeedsColoring(m_current) || RedrawLacks(m_current)))
        {
            WithColors(m_current, [this, id = m_current, simple = Simple(m_current)](EngineError const& e) {
                if (e.Ok() && id == m_current && simple == Simple(id)) CopyResult(); // (else another picture was asked for)
                else if (e.Ok() || e.Cancelled()) ShowMessage(Str(L"MsgCopyCancelled"), InfoBarSeverity::Informational);
                else ShowMessage(StrF(L"MsgCopyFailed", {ColoringErrorText(e)}), InfoBarSeverity::Error);
            });
            co_return;
        }

        // The result as composed now, with the current operations (what the viewer shows).
        if (auto it = m_work.find(m_current); it != m_work.end() && it->second.job && it->second.key == JobKey() && CanSaveCurrent())
        {
            auto job = it->second.job;
            PostOptions post = PostFor(m_current, true);
            SkinWork const skin = SkinFor(m_current);
            // As it would be saved: at the original's size with Resize back to original size.
            PixelSize back{};
            if (EngineImage const& source = it->second.source; source && InEffect(m_current).resizeBack)
                back = OriginalSize({uint32_t(Ctx().engine.srup_image_width(source.get())), uint32_t(Ctx().engine.srup_image_height(source.get()))},
                                    it->second.options.resize);
            back = SavedSize(it->second, back);
            uint64_t const id = m_current;
            RunStatusText().Text(Str(L"CopyStatus"));
            auto dispatcher = DispatcherQueue();
            co_await resume_background();
            // A very large result can run out of memory and the encoder can fail: either is a message, not a crash.
            EngineError error;
            InMemoryRandomAccessStream stream;
            try
            {
                if (post.colorFix == ColorFix::AdaIN) post.stats = MeasureColorStats(*job);
                skin.Make(post);
                std::vector<uint8_t> rgb;
                error = ComposeResult(*job, post, rgb);
                if (error.Ok())
                {
                    uint32_t w = uint32_t(job->Grid().output_width), h = uint32_t(job->Grid().output_height);
                    if (back.w > 0 && (w != back.w || h != back.h))
                    {
                        rgb = ResizeRgb8(rgb.data(), int32_t(w), int32_t(h), {0, 0, double(w), double(h)}, int32_t(back.w), int32_t(back.h));
                        w = back.w;
                        h = back.h;
                    }
                    std::vector<uint8_t> bgra(size_t(w) * h * 4);
                    for (size_t i = 0, n = size_t(w) * h; i < n; ++i)
                    {
                        bgra[i * 4 + 0] = rgb[i * 3 + 2];
                        bgra[i * 4 + 1] = rgb[i * 3 + 1];
                        bgra[i * 4 + 2] = rgb[i * 3 + 0];
                        bgra[i * 4 + 3] = 255;
                    }
                    rgb = {};
                    auto encoder = co_await BitmapEncoder::CreateAsync(BitmapEncoder::PngEncoderId(), stream);
                    encoder.SetPixelData(BitmapPixelFormat::Bgra8, BitmapAlphaMode::Ignore, w, h, 96, 96, bgra);
                    co_await encoder.FlushAsync();
                    stream.Seek(0);
                }
            }
            catch (std::bad_alloc const&)
            {
                error.status = SRUP_E_HOST_OUT_OF_MEMORY;
                error.message = ToUtf8(Str(L"ErrorNoHostMemory"));
            }
            catch (hresult_error const& ex)
            {
                error.status = SRUP_E_INTERNAL;
                error.message = ToUtf8(ex.message());
            }
            dispatcher.TryEnqueue([weak, error, stream, id, of = post.redrawn ? post.redrawn->JobId() : 0] {
                auto self = weak.get();
                if (!self) return;
                self->UpdateRunEstimate();
                if (error.soft && id == self->m_current && self->SoftBreaks(id, of)) return void(self->CopyResult()); // once more, without any soft part
                if (!error.Ok())
                {
                    self->ShowMessage(StrF(L"MsgCopyFailed", {FromUtf8(error.message)}), InfoBarSeverity::Error);
                    return;
                }
                // Another program holding the clipboard makes this throw.
                try
                {
                    PutPicture(stream, nullptr);
                    self->ShowMessage(Str(L"MsgCopied"), InfoBarSeverity::Success);
                }
                catch (hresult_error const& ex)
                {
                    self->ShowMessage(StrF(L"MsgCopyFailed", {ex.message()}), InfoBarSeverity::Error);
                }
            });
            co_return;
        }

        // A saved result that matches the settings, or a dropped result shown on its own: the file itself.
        std::wstring path;
        if (item->viewOnly) path = item->path;
        else if (item->state == ItemState::Saved && item->resultKey == JobKey()) path = item->outputPath;
        if (path.empty())
        {
            ShowMessage(Str(L"MsgNothingToCopy"), InfoBarSeverity::Informational);
            co_return;
        }
        try
        {
            StorageFile file = co_await StorageFile::GetFileFromPathAsync(path);
            auto self = weak.get();
            if (!self) co_return;
            PutPicture(nullptr, file);
            self->ShowMessage(Str(L"MsgCopied"), InfoBarSeverity::Success);
        }
        catch (hresult_error const& ex)
        {
            if (auto self = weak.get()) self->ShowMessage(StrF(L"MsgCopyFailed", {ex.message()}), InfoBarSeverity::Error);
        }
    }

    // A picture on the clipboard (a screenshot, a copied image) becomes a PNG in this session's temporary folder and
    // is queued like a file; its result is not saved automatically, so Save as decides where it goes.
    fire_and_forget MainWindow::PastePicture(DataPackageView content)
    {
        auto weak = get_weak();
        uint32_t const number = ++m_pasteCounter;
        std::wstring const folder = PasteFolder();
        std::wstring const name = std::wstring(StrF(L"PastedName", {std::to_wstring(number)})) + L".png";
        try
        {
            auto reference = co_await content.GetBitmapAsync();
            auto input = co_await reference.OpenReadAsync();
            auto decoder = co_await BitmapDecoder::CreateAsync(input);
            uint32_t const w = decoder.OrientedPixelWidth(), h = decoder.OrientedPixelHeight();
            // Alpha is ignored: many programs put 32-bit pictures with zero alpha on the clipboard.
            auto data = co_await decoder.GetPixelDataAsync(BitmapPixelFormat::Bgra8, BitmapAlphaMode::Ignore, BitmapTransform(),
                                                           ExifOrientationMode::RespectExifOrientation, ColorManagementMode::ColorManageToSRgb);
            com_array<uint8_t> pixels = data.DetachPixelData();
            for (uint32_t i = 3; i < pixels.size(); i += 4) pixels[i] = 255;
            std::error_code ec;
            std::filesystem::create_directories(folder, ec);
            StorageFolder target = co_await StorageFolder::GetFolderFromPathAsync(folder);
            StorageFile file = co_await target.CreateFileAsync(name, CreationCollisionOption::ReplaceExisting);
            {
                auto output = co_await file.OpenAsync(FileAccessMode::ReadWrite);
                auto encoder = co_await BitmapEncoder::CreateAsync(BitmapEncoder::PngEncoderId(), output);
                encoder.SetPixelData(BitmapPixelFormat::Bgra8, BitmapAlphaMode::Ignore, w, h, 96, 96, pixels);
                co_await encoder.FlushAsync();
            }
            auto self = weak.get();
            if (!self) co_return;
            self->m_pastedPaths.insert(file.Path().c_str());
            self->AddPaths({std::wstring(file.Path())});
        }
        catch (std::bad_alloc const&) // also what an E_OUTOFMEMORY of the calls above becomes
        {
            if (auto self = weak.get()) self->ShowMessage(StrF(L"MsgPasteFailed", {Str(L"ErrorNoHostMemory")}), InfoBarSeverity::Error);
        }
        catch (hresult_error const& ex)
        {
            if (auto self = weak.get()) self->ShowMessage(StrF(L"MsgPasteFailed", {ex.message()}), InfoBarSeverity::Error);
        }
    }

    std::wstring MainWindow::PasteFolder()
    {
        wchar_t temp[MAX_PATH + 1];
        DWORD const n = GetTempPathW(MAX_PATH + 1, temp);
        std::wstring folder = n ? std::wstring(temp, n) : std::wstring();
        return folder + L"SR Upscale\\pasted-" + std::to_wstring(GetCurrentProcessId());
    }

    void MainWindow::RemovePastedFiles()
    {
        if (m_pasteCounter == 0) return;
        std::error_code ec;
        std::filesystem::remove_all(PasteFolder(), ec);
    }

    // The folders of earlier starts that did not close (a crash, or ended from outside). Not on the UI thread.
    void MainWindow::RemoveForgottenPastes()
    {
        std::error_code ec, ignored;
        std::filesystem::directory_iterator it(std::filesystem::path(PasteFolder()).parent_path(), ec), end;
        for (; !ec && it != end; it.increment(ec))
        {
            std::wstring const name = it->path().filename().wstring();
            if (name.rfind(L"pasted-", 0) != 0 || name.size() == 7 || name.find_first_not_of(L"0123456789", 7) != std::wstring::npos) continue;
            HANDLE const process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, wcstoul(name.c_str() + 7, nullptr, 10));
            bool const ended = !process && GetLastError() == ERROR_INVALID_PARAMETER; // anything else: it may be running
            if (process) CloseHandle(process);
            if (ended) std::filesystem::remove_all(it->path(), ignored);
        }
    }
}
