// What the Settings dialog asks of the main window about the models folder, the VAE folder, the model list and the
// downloads (UI design 7 and 8): the window owns them, the dialog shows them and passes the user's actions on.
#pragma once

#include "Downloader.h"
#include "ModelCatalog.h"

#include <functional>
#include <optional>

namespace srup_app
{
    // Texts shared by the window and the dialog (MainWindow.Models.cpp).
    std::wstring DownloadName(DownloadFile const& f);       // "INT8 model"
    std::wstring DownloadChoiceText(DownloadFile const& f); // "INT8 model, 4.0 GB, about 6.6 GB of graphics memory"
    std::wstring DownloadNoteText(DownloadFile const& f);   // what it is for: "Suggested for cards with less than 16 GB."
    std::wstring DownloadFailureText(Downloader::Status const& s); // of one that failed: why, and what helps
    std::wstring DownloadStatusText(Downloader::Status const& s); // "INT8 model: 1.4 of 4.0 GB, 48 MB/s, about 1 min left"

    // The project's page of files for colors, tones and Fill, as last read (ModelPage.h).
    enum class PageState { Unread, Reading, Ready, Failed };
    struct PageView
    {
        PageState state = PageState::Unread;
        std::vector<DownloadFile const*> files; // group by group; kept while it is read again
        int newer = 0;                          // files there that need a newer version
        std::wstring error;                     // Failed
    };
    std::wstring PageRowName(DownloadFile const& f); // "Vintage film", under its group's heading
    winrt::hstring PageGroupName(PageGroup group);   // that heading: "Colorize (Kandinsky)"

    struct ModelsHost
    {
        virtual ModelCatalog const& Catalog() const = 0;
        virtual ModelFile const* Selected() const = 0;     // the model chosen in the main window, or none
        virtual bool CatalogPending() const = 0;           // a scan is running
        virtual bool Installed(DownloadFile const& f) const = 0; // the file (or, for the VAE, any VAE; for the selection model, a later one) is here
        virtual bool Superseded(DownloadFile const& f) const = 0; // an adapter for tones, or a selection model, of which a later version is here or on the page
        virtual std::optional<Downloader::Status> DownloadState(DownloadFile const& f) const = 0;
        virtual std::vector<Downloader::Status> Downloads() const = 0; // every one there is
        virtual DownloadFile const* Needed(DownloadFile const& f) const = 0; // the file it needs that is missing (the VAE), or null
        virtual bool HasModel(int32_t variant) const = 0; // a file of the 4B or the 2B model is here
        virtual PageView const& Page() const = 0;
        virtual void ReadPage() = 0; // in the background; the listener hears of its end
        virtual void StartDownload(DownloadFile const& f) = 0;   // fetches Needed() too
        virtual void PauseDownload(DownloadFile const& f) = 0;
        virtual void CancelDownload(DownloadFile const& f) = 0;
        virtual void ChangeModelsFolder(std::wstring const& folder) = 0; // empty: the application's own models folder
        virtual void ChangeVaeFolder(std::wstring const& folder) = 0;    // empty: found automatically again
        virtual void RescanModelsNow() = 0;
        virtual bool LookChanged() = 0; // another look or color is in the settings: the window behind the dialog takes it over; false: at the next start
        // One listener (the open dialog): called with true when the list changed, false for download progress only.
        virtual void SetModelsListener(std::function<void(bool catalogChanged)> listener) = 0;

    protected:
        ~ModelsHost() = default;
    };
}
