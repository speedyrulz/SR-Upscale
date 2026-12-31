// "Small face fix" in the main window: its switch, and the search for the faces. A photo is looked through once, beside its upscale; what is
// found chooses the windows that are drawn again (SmallFaces.h), and when they are there, they are looked through for the faces next to those: in
// the photo they were too small to be found. MainWindow.Redraw.cpp has the drawing.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "FaceFinder.h"
#include "FacesAt.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    // Off and dimmed, with the reason, while a video is shown or where it cannot be done; the setting is kept. All in the tooltip, first why it is off.
    void MainWindow::UpdateSmallFacesUi()
    {
        bool const was = m_loading;
        m_loading = true;
        QueueItem const* const item = m_queue.Find(m_current);
        hstring off = item && item->kind == ItemKind::Video ? Str(L"SmallFacesNoteVideo") : hstring(RedrawOff().first);
        if (int32_t const scale = ScaleShown(); off.empty() && scale && !FacesAt(scale)) // (where True size makes the photo smaller it is 4)
        {
            // A saved picture that was opened again has no job until something is to be made of it: then its record alone says that it has faces.
            auto const w = m_work.find(m_current);
            auto const made = m_dropped.find(m_current);
            bool const job = w != m_work.end() && w->second.job;
            bool const ofRecord = job ? SmallFacesOfRecord(m_current) != nullptr
                                      : made != m_dropped.end() && made->second.applied && made->second.settings.smallFaces &&
                                            made->second.settings.FirstScale() == scale;
            if (!ofRecord) off = Str(L"SmallFacesNoteScale");
        }
        SmallFacesSwitch().IsEnabled(off.empty());
        SmallFacesSwitch().IsOn(off.empty() && Ctx().settings.options.smallFaces);
        hstring const what = Str(L"SmallFacesTip"), tip = off.empty() ? what + L" " + Str(L"SmallFacesNoteTime") : off + L" " + what;
        if (tip != m_smallFacesTip)
        {
            m_smallFacesTip = tip;
            Controls::ToolTipService::SetToolTip(SmallFacesRow(), box_value(tip)); // the row's: a switch that is off limits shows none
            Automation::AutomationProperties::SetHelpText(SmallFacesSwitch(), tip);
        }
        m_loading = was;
    }

    void MainWindow::OnSmallFacesToggled(Windows::Foundation::IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        Ctx().settings.options.smallFaces = SmallFacesSwitch().IsOn();
        m_previewHeld.clear(); // it is no part of PreviewView
        if (auto const w = m_work.find(m_current); w != m_work.end() && w->second.soft) SoftRetry(*w->second.soft);
        OnPostOptionsChanged();
        UpdateRunEstimate(); // of a photo without small faces only this line changes
    }

    std::shared_ptr<MainWindow::FaceFile> const& MainWindow::Faces()
    {
        static std::shared_ptr<FaceFile> const file = std::make_shared<FaceFile>(Ctx().exeDir + L"faces\\faces-1.safetensors");
        return file;
    }

    // The photo itself becomes another one, and all its tiles with it.
    void MainWindow::OnRedEyeToggled(Windows::Foundation::IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        Ctx().settings.options.redEye = RedEyeSwitch().IsOn();
        OnJobOptionsChanged();
    }

    // Or the switch would seem to do nothing. "": it is off for this one.
    std::wstring MainWindow::RedEyeNote(ItemWork const& w) const
    {
        if (!w.job || w.redEyes == -1) return {};
        return std::wstring(w.redEyes < 0    ? Str(L"RedEyeFailed")
                            : w.redEyes == 0 ? Str(L"RedEyeNone")
                            : w.redEyes == 1 ? Str(L"RedEyeDoneOne")
                                             : StrF(L"RedEyeDone", {std::to_wstring(w.redEyes)}));
    }

    // The network that finds them, read when it is wanted first; any thread but this one. nullptr: its file is not there, or damaged.
    std::shared_ptr<FaceNet const> MainWindow::FaceFile::Net()
    {
        std::scoped_lock const only(lock);
        if (!net && !failed)
        {
            std::string error;
            net = FaceNet::Load(path, error);
            failed = !net;
        }
        return net;
    }

    // Whether this file's result is to have its small faces rebuilt.
    bool MainWindow::WantsSmallFaces(uint64_t id)
    {
        // Not in a result of a rented GPU: they were left out of it (Version::leftOut), and its tiles, which they are drawn from, are not here.
        if (auto const w = m_work.find(id); w != m_work.end() && w->second.rented && w->second.job) return false;
        QueueItem const* const item = m_queue.Find(id);
        return item && item->kind == ItemKind::Picture && OptionsFor(id).smallFaces && SmallFacesHere(id) && RedrawWorks();
    }

    // Whether they are rebuilt at the scale of its job. Else only those of a saved picture that was opened again. Never for Ultra upscale, which does the same
    // to the whole picture.
    bool MainWindow::SmallFacesHere(uint64_t id)
    {
        auto const it = m_work.find(id);
        if (it != m_work.end() && it->second.job ? IsUltra(it->second) : InEffect(id).ultra) return false;
        return FacesAt(it != m_work.end() && it->second.job ? AskedScale(it->second) : JobScale(id)) || SmallFacesOfRecord(id);
    }

    // The faces that a saved picture was made with, when it was opened again and its photo has the same size and scale as then. Else, or for
    // settings that the photo had before that: nullptr.
    std::shared_ptr<SmallFaces const> MainWindow::SmallFacesOfRecord(uint64_t id)
    {
        auto const it = m_work.find(id);
        auto const made = m_dropped.find(id);
        if (it == m_work.end() || !it->second.input || !it->second.job || made == m_dropped.end() || !made->second.applied || !made->second.settings.smallFaces) return nullptr;
        ItemWork const& w = it->second;
        RecordSettings const& r = made->second.settings;
        srup_grid const& g = FirstJob(w)->Grid();
        PixelSize const input{uint32_t(g.width), uint32_t(g.height)};
        bool const reduced = w.options.resize.mode == ResizeMode::TrueSize; // (by how much: `input`)
        bool const same = r.passes == 1 && r.FirstScale() == g.scale && r.smallFaces->input == input && r.options.trueSize == reduced && (reduced || r.options.resize == w.options.resize) &&
                          (r.options.resize.mode != ResizeMode::Auto || r.options.buckets == w.options.buckets);
        return same && !made->second.own.contains(FacesMadeWith(w)) ? r.smallFaces : nullptr;
    }

    // What the drawings of its small faces go by: the second search looks through these, and those made with something else can show other faces. (What the
    // Restore brush has is not in them.)
    std::wstring MainWindow::FacesMadeWith(ItemWork const& w) { return DrawnWith(w) + L"|" + (w.touched ? w.touched->key.OfPhoto().Text() : std::wstring()); }

    // The faces to rebuild in this photo, for the scale of its job. nullptr: none are wanted, or they are not known yet; then the search has begun, and
    // SmallFacesChanged is told. After that they can become more once: SmallFacesDrawn. Without `look` no search begins.
    std::shared_ptr<SmallFaces const> MainWindow::SmallFacesOf(uint64_t id, bool look)
    {
        auto const it = m_work.find(id);
        if (it == m_work.end() || !it->second.input || !it->second.job || !WantsSmallFaces(id)) return nullptr;
        ItemWork& w = it->second;
        PhotoFaces& f = w.faces;
        if (f.of.lock() != w.input) // another photo, or the same at another size
        {
            f = {};
            f.of = w.input;
        }
        if (f.failed) return nullptr;
        double const scale = FirstJob(w)->Grid().scale;
        PixelSize const input{uint32_t(FirstJob(w)->Grid().width), uint32_t(FirstJob(w)->Grid().height)};
        std::wstring const settings = FacesMadeWith(w);
        if (f.plan && f.scale == scale && f.settings == settings) return f.plan;
        if (f.plan) f.plan = nullptr, f.search = nullptr; // what the second search has found was in other drawings
        f.covered.reset();
        f.settings = settings;
        // A saved picture that was opened again has the faces it was made with, whatever would be found today. Of the same part of the photo, that is.
        if (auto const made = SmallFacesOfRecord(id))
        {
            f.search = nullptr;
            f.scale = scale;
            f.plan = made;
            return f.plan;
        }
        if (RedrawLayer const* const layer = w.redrawn.get(); layer && layer->JobId() == FirstJob(w)->Id() && layer->For().faces) // an earlier version is back
        {
            f.search = nullptr;
            f.scale = scale;
            f.plan = layer->For().faces;
            if (f.plan->searched) f.covered = layer->Covered();
            return f.plan;
        }
        if (f.found)
        {
            f.search = nullptr;
            f.scale = scale;
            f.plan = std::make_shared<SmallFaces const>(FacesOf(*f.found, input, scale, f.blurred));
            return f.plan;
        }
        if (!f.search && look) LookForFaces(id, f, {}, 3.0);
        return nullptr;
    }

    // Whether a file has to wait: more faces can still come.
    bool MainWindow::SmallFacesWait(uint64_t id, bool look)
    {
        auto const faces = SmallFacesOf(id, look);
        if (faces) return !faces->searched;
        auto const it = m_work.find(id);
        return it != m_work.end() && it->second.faces.search && WantsSmallFaces(id);
    }

    // All windows of SmallFacesOf are drawn, `windows` in their order, nullptr for one that could not be: they are looked through, once.
    void MainWindow::SmallFacesDrawn(uint64_t id, std::shared_ptr<SmallFaces const> const& of, std::vector<RedrawnCutPtr> windows)
    {
        auto const it = m_work.find(id);
        if (it == m_work.end()) return;
        PhotoFaces& f = it->second.faces;
        if (!of || f.plan != of || of->searched || f.search) return;
        if (windows.size() != of->windows.size()) windows.assign(of->windows.size(), nullptr); // then the first search has the last word
        LookForFaces(id, f, std::move(windows), 3.0 / f.scale);
    }

    void MainWindow::SmallFacesChanged(uint64_t id)
    {
        GoOnRedraw(id);
    }

    // In the photo, or in the windows when there are any.
    void MainWindow::LookForFaces(uint64_t id, PhotoFaces& f, std::vector<RedrawnCutPtr> windows, double enlarged)
    {
        f.search = std::make_unique<FaceSearchUnderWay>();
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, uint64_t id, std::shared_ptr<std::atomic<bool>> stop,
           std::shared_ptr<FaceFile> file, EngineImage photo, std::vector<RedrawnCutPtr> windows, double enlarged) -> fire_and_forget {
            co_await resume_background();
            std::vector<std::vector<FaceBox>> found;
            std::vector<FaceBox> blurred;
            bool ok = false;
            size_t const count = windows.size();
            std::vector<size_t> drawn;
            for (size_t i = 0; i < count; ++i)
                if (windows[i] && !windows[i]->haze) drawn.push_back(i); // (where the upscale stays, nothing is looked for)
            try
            {
                FaceSearch how;
                how.enlarged = enlarged;
                if (!count) how.sure = kWeakFace; // for the crowds
                how.stop = [stop] { return stop->load(); };
                if (count && drawn.empty()) ok = true;
                else if (auto const net = file->Net())
                {
                    std::vector<FacePhoto> photos;
                    EngineApi const& api = Ctx().engine;
                    if (windows.empty())
                        photos.push_back(PhotoOf(api.srup_image_rgb8(photo.get()), api.srup_image_width(photo.get()), api.srup_image_height(photo.get()),
                                                 size_t(api.srup_image_width(photo.get())) * 3, 3, false));
                    for (size_t const i : drawn) photos.push_back(PhotoOf(windows[i]->picture));
                    ok = net->FindAll(photos, how, found);
                    if (ok && windows.empty()) ok = FindBlurred(*net, photos[0], how, blurred); // at every scale: the finds stay when it changes
                }
            }
            catch (std::bad_alloc const&)
            {
                ok = false;
            }
            if (count) // of each window
            {
                std::vector<std::vector<FaceBox>> all(count);
                for (size_t i = 0; ok && i < std::min(found.size(), drawn.size()); ++i) all[drawn[i]] = std::move(found[i]);
                found = std::move(all);
            }
            dispatcher.TryEnqueue([weak, id, stop, ok, second = count > 0, found = std::move(found), blurred = std::move(blurred)]() mutable {
                auto self = weak.get();
                if (!self || self->m_closing || *stop) return;
                auto const it = self->m_work.find(id);
                if (it == self->m_work.end() || !it->second.faces.search || it->second.faces.search->stop != stop) return;
                PhotoFaces& f = it->second.faces;
                f.search = nullptr;
                if (second && f.plan)
                {
                    // (Where that search is not possible, those of the first are all there are.)
                    for (auto& boxes : found) // from the pixels of the drawings to the photo's
                        for (FaceBox& b : boxes)
                            for (float* const v : {&b.x0, &b.y0, &b.x1, &b.y1}) *v = float(*v / f.scale);
                    f.plan = std::make_shared<SmallFaces const>(WithMore(*f.plan, found, f.scale));
                }
                else if (!second && ok && found.size() == 1) f.found = std::move(found[0]), f.blurred = std::move(blurred);
                else f.failed = true;
                self->SmallFacesChanged(id);
            });
        }(get_weak(), DispatcherQueue(), id, f.search->stop, Faces(), m_work.at(id).input, std::move(windows), enlarged);
    }
}
