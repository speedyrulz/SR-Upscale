// Video items in the queue (video plan, work package A1): a video is read with the video backend when it is added, shows
// its output size and an estimate before the run, and is made by a video job after the pictures, one video at a time.
// Pause keeps the job in memory; Stop (also when the window closes) writes what is in hand and leaves the job to be
// continued, also after a restart, when unfinished jobs come back as paused items with Continue and Discard.
//
// The backend is the video module (ModuleVideo.h) when the build has it, else the test one (FakeVideo.h).
#include "pch.h"
#include "MainWindow.xaml.h"

#include "Announce.h"
#include "AppContext.h"
#include "FakeVideo.h"
#include "ModuleVideo.h"
#include "PaneGroups.h"
#include "TextFit.h"

#include <filesystem>

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        std::wstring Wide(std::string const& s)
        {
            if (s.empty()) return {};
            int const n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
            std::wstring w(size_t(n), L'\0');
            MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
            return w;
        }

        std::wstring NameOf(std::wstring const& path)
        {
            size_t const p = path.find_last_of(L"\\/");
            return p == std::wstring::npos ? path : path.substr(p + 1);
        }

        std::wstring Duration(double seconds)
        {
            long const s = std::max(1L, std::lround(seconds));
            if (s < 60) return std::to_wstring(s) + L" s";
            if (s < 3600) return std::to_wstring(s / 60) + L" min " + std::to_wstring(s % 60) + L" s";
            return std::to_wstring(s / 3600) + L" h " + std::to_wstring((s % 3600) / 60) + L" min";
        }

        std::wstring Rate(double fps)
        {
            wchar_t buffer[32];
            swprintf_s(buffer, fps >= 10 ? L"%.0f" : L"%.1f", fps);
            return buffer;
        }

        wchar_t const* ModeKey(VideoMode mode)
        {
            switch (mode)
            {
            case VideoMode::Hd: return L"VideoModeHd";
            case VideoMode::X2: return L"VideoMode2x";
            case VideoMode::X4: return L"VideoMode4x";
            default: return L"VideoModeFullHd";
            }
        }

        constexpr VideoMode kModes[] = {VideoMode::Hd, VideoMode::FullHd, VideoMode::X2, VideoMode::X4};

        bool Runnable(QueueItem const& q)
        {
            return q.kind == ItemKind::Video && q.video.probed && q.video.outWidth > 0 && !(q.video.jobFile.empty() && q.video.sizeRefused) &&
                   (q.state == ItemState::Waiting || q.state == ItemState::Paused || q.state == ItemState::Cancelled || q.state == ItemState::Failed);
        }

        bool Exists(std::wstring const& path) { return GetFileAttributesW(path.c_str()) != INVALID_FILE_ATTRIBUTES; }

        // A job stopped for its model (none loaded, changed, another one) is not broken: once the model named in the
        // message is loaded it goes on, so its row stays paused, with Continue.
        bool ModelProblem(VideoJobProblem p)
        {
            return p == VideoJobProblem::NoModel || p == VideoJobProblem::ModelChanged || p == VideoJobProblem::OtherModel;
        }
    }

    // ---- start and end -------------------------------------------------------------------------------------------

    // The backend. No list of unfinished jobs is kept: a job is found again only when its source is opened again
    // (FindVideoJob, when the video is read). A list left beside the program by an earlier version is deleted.
    void MainWindow::SetupVideo()
    {
        if (m_videoBackend) return;
        SetVideoTilePipeline(Ctx().settings.tilePipeline);
        for (wchar_t const* old : {L"unfinished-video-jobs.txt", L"unfinished-videos.txt"})
            DeleteFileW((Ctx().homeDir + old).c_str());
        // The video module when this build has it; SRUP_VIDEO_BACKEND=fake (or a build without it): the test backend.
        wchar_t choice[16] = {};
        bool const fake = GetEnvironmentVariableW(L"SRUP_VIDEO_BACKEND", choice, DWORD(std::size(choice))) > 0 && _wcsicmp(choice, L"fake") == 0;
        // A job's frames go to the engine's thread in turn with the pictures' (Engine::CallBlocking), once there is one.
        auto engine = m_videoEngine;
        VideoEngineCall const call = [engine](std::function<bool(srup_engine*, uint64_t, wchar_t const*)> const& fn) {
            Engine* e = engine->load();
            return e && e->CallBlocking(fn);
        };
        if (!fake) m_videoBackend = std::shared_ptr<VideoBackend>(MakeModuleVideoBackend(std::wstring(), call));
        if (!m_videoBackend) m_videoBackend = std::shared_ptr<VideoBackend>(MakeFakeVideoBackend(std::wstring()));
    }

    // The unfinished job of a video opened again: a job file beside where its output goes ("<stem>*.srjob", any
    // number and container) whose source is this file. Any thread (reads files only); empty when there is none.
    std::wstring MainWindow::FindVideoJob(std::shared_ptr<VideoBackend> const& backend, std::wstring const& source, std::wstring const& stem,
                                          VideoJobInfo& info)
    {
        if (stem.empty()) return {};
        size_t const slash = stem.find_last_of(L"\\/");
        std::wstring const dir = slash == std::wstring::npos ? std::wstring() : stem.substr(0, slash + 1);
        WIN32_FIND_DATAW fd{};
        HANDLE const h = FindFirstFileW((stem + L"*.srjob").c_str(), &fd);
        if (h == INVALID_HANDLE_VALUE) return {};
        std::wstring found;
        do
        {
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
            std::wstring const jobFile = dir + fd.cFileName;
            std::string error;
            VideoJobInfo i;
            if (backend->Inspect(jobFile, i, error) && SamePath(i.spec.source, source))
            {
                found = jobFile;
                info = std::move(i);
            }
        } while (found.empty() && FindNextFileW(h, &fd));
        FindClose(h);
        return found;
    }

    // A video's item takes the job found for it (FindVideoJob): paused, with what the job keeps.
    void MainWindow::AttachVideoJob(QueueItem& q, std::wstring const& jobFile, VideoJobInfo const& info)
    {
        q.video.jobFile = jobFile;
        q.state = ItemState::Paused;
        q.video.mode = info.spec.mode;
        q.video.outWidth = info.outWidth;
        q.video.outHeight = info.outHeight;
        q.video.framesDone = info.framesDone;
        q.video.interrupted = true;
        q.video.sizeRefused = false;
        q.video.sizeRefusal.clear();
        q.video.planRefusal.clear();
        SetVideoModel(q.video, info.frameFunction);
        SetVideoJobEncoding(q.video, info);
        q.video.framesPerSecond = EstimateVideo(q, info.source, info.outWidth, info.outHeight);
    }

    // The window closes: a job running or paused writes what it has in hand and stays to be continued.
    void MainWindow::StopVideosForClose()
    {
        if (m_videoTimer) m_videoTimer.Stop();
        // A rewrite of a finished MP4 stops at its next packet and deletes its copy (".rewrite.mp4"); the file it was
        // rewriting stays as it was.
        m_rewrites->cancel = true;
        for (int i = 0; i < 500 && m_rewrites->running > 0; ++i) Sleep(20);
        if (!m_videoJob) return;
        m_videoJob->Stop();
        m_videoJob->Wait(15);
        m_videoJob.reset();
        m_videoItem = 0;
        if (m_videoRunning) SetThreadExecutionState(ES_CONTINUOUS);
        m_videoRunning = false;
    }

    // ---- reading a video when it is added ------------------------------------------------------------------------

    // Every video item not read yet is read on the thread pool; those read before get their frame sources back (the
    // queue was replaced around them).
    void MainWindow::ProbeVideos()
    {
        if (!m_videoBackend) return;
        for (auto const& item : m_queue.Items())
        {
            if (item.kind != ItemKind::Video) continue;
            if (item.video.probed)
            {
                if (!m_videoSources.count(item.id)) RefreshVideoSources(item.id, false);
                if (auto f = m_videoFacts.find(item.id); f != m_videoFacts.end())
                    m_sizeById[item.id] = {uint32_t(f->second.width), uint32_t(f->second.height)};
                continue;
            }
            if (item.state != ItemState::Waiting || !m_videoProbing.insert(item.id).second) continue;
            // Where its output would go, without the number and the extension: an unfinished job is looked for there.
            std::wstring stem = OutputStemFor(item, Ctx().settings);
            [](std::shared_ptr<VideoBackend> backend, std::wstring path, std::wstring stem, uint64_t id, weak_ref<MainWindow> weak,
               Microsoft::UI::Dispatching::DispatcherQueue dispatcher) -> fire_and_forget {
                co_await resume_background();
                VideoFacts facts;
                std::string error;
                bool const ok = backend->Probe(path, facts, error);
                VideoJobInfo info;
                std::wstring jobFile = ok ? FindVideoJob(backend, path, stem, info) : std::wstring();
                dispatcher.TryEnqueue([weak, id, ok, facts = std::move(facts), error = std::move(error), jobFile = std::move(jobFile),
                                       info = std::move(info)]() mutable {
                    if (auto self = weak.get()) self->OnVideoProbed(id, ok, std::move(facts), std::move(error), jobFile, info);
                });
            }(m_videoBackend, item.path, std::move(stem), item.id, get_weak(), DispatcherQueue());
        }
    }

    void MainWindow::OnVideoProbed(uint64_t id, bool ok, VideoFacts facts, std::string error, std::wstring const& jobFile, VideoJobInfo const& job)
    {
        m_videoProbing.erase(id);
        QueueItem* item = m_queue.Find(id);
        if (!item || m_closing) return;
        if (!ok)
        {
            item->state = ItemState::Failed;
            item->error = Wide(error);
            m_sizeById[id] = {0, 0};
        }
        else
        {
            item->video.probed = true;
            Ctx().videoEncoders = m_videoBackend->Encoders(); // probed with the file, on the thread pool
            item->video.mode = Ctx().settings.video.mode;
            item->video.frameRate = facts.frameRate;
            item->video.framesTotal = facts.frameCount;
            m_sizeById[id] = {uint32_t(facts.width), uint32_t(facts.height)};
            m_videoFacts[id] = std::move(facts);
            // Opened again with its job unfinished: it continues from there (Upscale), or Cancel ends the job.
            if (!jobFile.empty() && item->video.jobFile.empty()) AttachVideoJob(*item, jobFile, job);
            else PlanVideoItem(*item);
            RefreshVideoSources(id, false);
        }
        RefreshRow(id);
        if (id == m_current)
        {
            if (ok) OpenPlayer(id);
            UpdateSizesText();
            UpdateRunEstimate();
            UpdateVideoUi();
        }
    }

    // The output size for the item's mode, and the speed expected for it.
    void MainWindow::PlanVideoItem(QueueItem& item)
    {
        auto f = m_videoFacts.find(item.id);
        if (f == m_videoFacts.end() || !m_videoBackend) return;
        int32_t w = 0, h = 0;
        std::string why;
        if (!m_videoBackend->PlanSize(f->second, item.video.mode, w, h, &why)) w = h = 0;
        item.video.planRefusal = w > 0 ? std::wstring() : Wide(why);
        item.video.outWidth = w;
        item.video.outHeight = h;
        item.video.framesPerSecond = w > 0 ? EstimateVideo(item, f->second, w, h) : 0;
        // Before a job: whether the encoder settings can write this size (else Upscale leaves the video alone).
        item.video.sizeRefused = false;
        item.video.sizeRefusal.clear();
        if (w > 0 && item.video.jobFile.empty())
        {
            ResolvedVideo const encode = ResolveVideo(Ctx().settings.video, Ctx().videoEncoders, f->second.streams);
            VideoSizeCheck const c = m_videoBackend->CheckSize(f->second, item.video.mode, encode);
            item.video.sizeRefused = !c.ok;
            item.video.sizeRefusal = Wide(c.refusal);
        }
    }

    // After the encoder settings change: the videos without a job are checked against them again.
    void MainWindow::RecheckVideoSizes()
    {
        for (auto const& q : m_queue.Items())
            if (q.kind == ItemKind::Video && q.video.probed && q.video.jobFile.empty() && q.state != ItemState::Running && q.state != ItemState::Saved)
                if (QueueItem* v = m_queue.Find(q.id))
                {
                    bool const was = v->video.sizeRefused;
                    PlanVideoItem(*v);
                    if (was != v->video.sizeRefused) RefreshRow(v->id);
                }
        UpdateUpscaleUi();
    }

    hstring MainWindow::VideoModeLabel(VideoMode mode) const { return Str(ModeKey(mode)); }

    void MainWindow::SetVideoJobEncoding(VideoItem& v, VideoJobInfo const& info)
    {
        v.jobEncodeKnown = true;
        v.jobEncode = info.spec.encode;
        v.jobEncodingNote = Wide(info.encodingNote);
    }

    // ---- which model makes a video's frames --------------------------------------------------------------------------

    void MainWindow::SetVideoModel(VideoItem& v, std::string const& frameFunction)
    {
        FrameFunctionModel const m = ModelOfFrameFunction(frameFunction);
        v.modelFingerprint = m.fingerprint;
        v.modelHeadline = m.headline;
        v.jobCreativity = m.creativity;
        v.jobVaePrecision = m.vaePrecision;
        v.jobOwnTones = m.ownTones;
    }

    // The model as the Model list names it when its file is there, else as the job file does; empty without a model.
    std::wstring MainWindow::VideoModelName(VideoItem const& v) const
    {
        if (v.modelFingerprint.empty()) return {};
        for (auto const& t : m_catalog.transformers)
            if (v.modelFingerprint == t.info.fingerprint) return DescribeModel(t.info);
        return v.modelHeadline.empty() ? Wide(v.modelFingerprint.substr(0, 19)) : Wide(v.modelHeadline);
    }

    // "FP16", "BF16" for the record's and the identity's "fp16", "bf16".
    std::wstring MainWindow::VaePrecisionLabel(std::string const& name) const
    {
        std::wstring w = Wide(name);
        for (auto& c : w) c = static_cast<wchar_t>(towupper(c));
        return w;
    }

    // The VAE precision a job would be computed with now: the loaded model's, else the one chosen in Settings.
    VaePrecision MainWindow::CurrentVaePrecision() const
    {
        return m_modelState == ModelState::Loaded ? m_loadedVaePrecision : Ctx().settings.vaePrecision;
    }

    // The fingerprint of the transformer a new video job would use: the loaded one, else the one chosen.
    std::string MainWindow::ChosenModelKey() const
    {
        std::wstring const& path = m_loadedModel.empty() ? Ctx().settings.model : m_loadedModel;
        for (auto const& t : m_catalog.transformers)
            if (SamePath(t.path, path)) return t.info.fingerprint;
        return {};
    }

    // The speed expected for the item, as this session measured it with the model its job has (or will have).
    double MainWindow::EstimateVideo(QueueItem const& item, VideoFacts const& facts, int32_t w, int32_t h) const
    {
        std::string const key = item.video.modelFingerprint.empty() ? ChosenModelKey() : item.video.modelFingerprint;
        return m_videoBackend ? m_videoBackend->EstimatedFramesPerSecond(facts, w, h, key) : 0;
    }

    // The estimates of the videos not running, after a measurement or a change of model.
    void MainWindow::ReestimateVideos()
    {
        for (auto const& q : m_queue.Items())
        {
            if (q.kind != ItemKind::Video || !q.video.probed || q.video.outWidth <= 0 || q.id == m_videoItem) continue;
            if (q.state != ItemState::Waiting && q.state != ItemState::Cancelled && q.state != ItemState::Paused) continue;
            auto f = m_videoFacts.find(q.id);
            if (f == m_videoFacts.end()) continue;
            double const fps = EstimateVideo(q, f->second, q.video.outWidth, q.video.outHeight);
            if (fps == q.video.framesPerSecond) continue; // 0: none measured with this model, the row shows none
            if (QueueItem* item = m_queue.Find(q.id))
            {
                item->video.framesPerSecond = fps;
                RefreshRow(q.id);
            }
        }
        UpdateRunEstimate();
    }

    // The player's frame sources for a video item: the source, and the output as far as it is written (the job's,
    // the unfinished file's, or the finished file's). reopen: the player showing it is opened again at its position.
    // Only the video shown has them: each open file keeps a decoder, with 40 to 400 MB of pictures.
    void MainWindow::RefreshVideoSources(uint64_t id, bool reopen)
    {
        QueueItem const* item = m_queue.Find(id);
        if (!item || !m_videoBackend || !item->video.probed) return;
        if (id != m_current)
        {
            m_videoSources.erase(id);
            return;
        }
        PlayerSources& s = m_videoSources[id];
        std::string error;
        if (!s.before) s.before = m_videoBackend->OpenSource(item->path, error);
        s.after = nullptr;
        if (m_videoJob && m_videoItem == id) s.after = m_videoJob->OpenOutput();
        else if (!item->video.jobFile.empty())
        {
            VideoJobInfo info;
            if (m_videoBackend->Inspect(item->video.jobFile, info, error) && info.framesDone > 0) s.after = m_videoBackend->OpenUnfinished(info, error);
        }
        else if (item->state == ItemState::Saved && !item->outputPath.empty() && !item->video.rewriting)
        {
            auto f = m_videoFacts.find(id);
            s.after = m_videoBackend->OpenFinished(item->outputPath, f == m_videoFacts.end() ? 0 : f->second.startMicroseconds, error);
        }
        if (reopen) ReopenPlayer(id);
    }

    // The player showing the item opened again with its sources as they are now, at the same position.
    void MainWindow::ReopenPlayer(uint64_t id)
    {
        if (id != m_playerItem || !m_player) return;
        double const position = m_player->PositionSeconds();
        double const divider = m_divider ? m_divider->Position() : 0.5;
        ClosePlayer();
        OpenPlayer(id);
        if (m_divider) m_divider->Position(divider);
        if (m_player && position > 0) SeekTo(position);
    }

    // ---- what a video row says ---------------------------------------------------------------------------------

    hstring MainWindow::VideoStateText(QueueItem const& item) const
    {
        VideoItem const& v = item.video;
        std::wstring const mode(Str(ModeKey(v.mode)));
        std::wstring const done = std::to_wstring(v.framesDone), total = std::to_wstring(v.framesTotal);
        switch (item.state)
        {
        case ItemState::Waiting:
        case ItemState::Cancelled:
        {
            if (!v.probed) return Str(L"QueueStateVideoReading");
            if (v.outWidth <= 0) return StrF(L"VideoModeUnavailable", {mode});
            std::wstring const w = std::to_wstring(v.outWidth), h = std::to_wstring(v.outHeight);
            if (v.sizeRefused && v.jobFile.empty()) return StrF(L"QueueStateVideoTooLarge", {mode, w, h});
            if (v.framesPerSecond > 0 && v.framesTotal > 0)
                return StrF(L"QueueStateVideoEstimate", {mode, w, h, Duration(double(v.framesTotal) / v.framesPerSecond), Rate(v.framesPerSecond)});
            return StrF(L"QueueStateVideo", {mode, w, h});
        }
        case ItemState::Running:
            if (v.framesPerSecond > 0 && v.framesTotal > v.framesDone)
                return StrF(L"QueueStateVideoRunning", {done, total, Duration(double(v.framesTotal - v.framesDone) / v.framesPerSecond)});
            return StrF(L"QueueStateVideoRunningNoEta", {done, total});
        case ItemState::Paused:
        {
            // Stopped by a problem: why, which the status line says only for a moment.
            if (!item.error.empty()) return StrF(L"QueueStateWithNote", {std::wstring(StrF(L"QueueStateVideoPaused", {done, total})), item.error});
            std::wstring const model = VideoModelName(v);
            return model.empty() ? StrF(L"QueueStateVideoPaused", {done, total}) : StrF(L"QueueStateVideoPausedModel", {done, total, model});
        }
        default: return {};
        }
    }

    // ---- the run ---------------------------------------------------------------------------------------------------

    bool MainWindow::AnyVideoToRun() const
    {
        return std::any_of(m_queue.Items().begin(), m_queue.Items().end(), Runnable);
    }

    // The videos one at a time, `prefer` first when it is one of them. `keepMessage`: the message shown stays.
    void MainWindow::StartVideoRun(uint64_t prefer, bool keepMessage)
    {
        if (PictureRun() || m_remoteAsking || !m_videoBackend) return;
        if (!m_videoRunning)
        {
            EndEdits();
            m_videoRunning = true;
            UpdateTouchUi();
            DropVersions(); // the memory is the videos'
            m_runNote.clear(); // the videos say how they went
            m_videoTried.clear();
            StopPreview();
            if (!keepMessage) MessageBar().IsOpen(false);
            SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED); // the PC stays awake during a run (UI design 9)
        }
        // Unloaded by a lost graphics device, not loaded because upscaling is on a rented GPU (LoadsByItself), or it failed then, when
        // the card was full: loaded first, on the engine's thread ahead of the video's frames.
        if ((m_modelState == ModelState::NotLoaded || m_modelState == ModelState::Failed) && !m_ejected && SelectedModel() && m_videoBackend->NeedsModel()) LoadSelectedModel();
        RunNextVideo(prefer);
    }

    void MainWindow::RunNextVideo(uint64_t prefer)
    {
        if (m_videoCreating) return; // one job at a time: the one being made goes on in OnVideoJobReady
        QueueItem* item = nullptr;
        if (QueueItem* p = m_queue.Find(prefer); p && Runnable(*p)) item = p;
        for (auto& q : m_queue.Items())
            if (!item && Runnable(q) && !m_videoTried.count(q.id)) item = m_queue.Find(q.id);
        if (!item)
        {
            FinishVideoRun(L"");
            return;
        }
        uint64_t const id = item->id;
        m_videoTried.insert(id);
        std::wstring const name = NameOf(item->path);

        // A job paused in memory continues; another one paused is stopped first (it stays to be continued).
        if (m_videoJob && m_videoItem == id)
        {
            m_videoJob->Start();
            item->state = ItemState::Running;
        }
        else
        {
            if (m_videoJob)
            {
                if (m_videoJob->State() == VideoJobState::Running)
                {
                    ShowMessage(Str(L"VideoOtherRunning"), InfoBarSeverity::Informational);
                    return;
                }
                uint64_t const other = m_videoItem;
                m_videoJob->Stop();
                m_videoJob->Wait(15);
                m_videoJob.reset();
                m_videoItem = 0;
                if (QueueItem* o = m_queue.Find(other)) o->state = ItemState::Paused;
                RefreshVideoSources(other, true);
                RefreshRow(other);
            }
            std::string error;
            std::wstring const jobFile = item->video.jobFile;
            VideoJobSpec spec;
            if (jobFile.empty())
            {
                auto const& s = Ctx().settings;
                auto f = m_videoFacts.find(id);
                ResolvedVideo const encode = ResolveVideo(s.video, Ctx().videoEncoders, f == m_videoFacts.end() ? SourceStreams{} : f->second.streams);
                if (!encode.ok) error = winrt::to_string(StrF(L"VideoNoEncoder", {name}));
                else
                {
                    std::set<std::wstring> reserved;
                    auto taken = [](std::wstring const& p) { return Exists(p) || Exists(VideoPartialPathFor(p)) || Exists(VideoJobFileFor(p)); };
                    spec.source = item->path;
                    spec.output = OutputPathFor(*item, s, taken, reserved, encode.container == VideoContainer::Mkv ? L".mkv" : L".mp4");
                    spec.mode = item->video.mode;
                    spec.encode = encode;
                    spec.creativity = VideoCreativity();
                    spec.overlap = s.overlap;
                }
            }
            if (!error.empty())
            {
                item->state = ItemState::Failed;
                item->error = Wide(error);
                RefreshRow(id);
                RunNextVideo(0);
                return;
            }
            // Creating or continuing a job starts its frame function, which may wait for the engine (a picture's run):
            // on the thread pool. The window carries on in OnVideoJobReady.
            m_videoCreating = id;
            item->state = ItemState::Running;
            RunStatusText().Text(StrF(L"RunStatusVideoStart", {ShortenMiddle(name, kStatusName)}));
            RefreshRow(id);
            UpdateUpscaleUi();
            [](std::shared_ptr<VideoBackend> backend, std::wstring jobFile, VideoJobSpec spec, uint64_t id, weak_ref<MainWindow> weak,
               Microsoft::UI::Dispatching::DispatcherQueue dispatcher) -> fire_and_forget {
                co_await resume_background();
                std::string error;
                VideoJobProblem problem = VideoJobProblem::Other;
                // The output folder, or a mirrored subfolder of it, may not exist yet.
                std::error_code ec;
                if (jobFile.empty()) std::filesystem::create_directories(std::filesystem::path(spec.output).parent_path(), ec);
                auto job = std::make_shared<std::unique_ptr<VideoJob>>(
                    jobFile.empty() ? backend->Create(spec, error, &problem) : backend->Resume(jobFile, error, &problem));
                bool const resumed = !jobFile.empty();
                if (!dispatcher.TryEnqueue([weak, id, job, error, problem, resumed] {
                        if (auto self = weak.get()) self->OnVideoJobReady(id, std::move(*job), error, problem, resumed);
                    }))
                    job->reset();
            }(m_videoBackend, jobFile, spec, id, get_weak(), DispatcherQueue());
            return;
        }
        StartVideoTimer(id);
    }

    // A job created or continued on the thread pool (RunNextVideo): it runs, unless the run was stopped meanwhile.
    void MainWindow::OnVideoJobReady(uint64_t id, std::unique_ptr<VideoJob> job, std::string error, VideoJobProblem problem, bool resumed)
    {
        if (m_videoCreating == id) m_videoCreating = 0;
        QueueItem* item = m_queue.Find(id);
        if (m_closing)
        {
            job.reset(); // never ran: its job file stays, to be continued
            return;
        }
        if (!job)
        {
            if (item)
            {
                item->state = ModelProblem(problem) && !item->video.jobFile.empty() ? ItemState::Paused : ItemState::Failed;
                item->error = ProblemMessage(problem, error, &item->video);
                RefreshRow(id);
                RunStatusText().Text(StrF(L"RunStatusVideoFailed", {ShortenMiddle(NameOf(item->path), kStatusName), item->error}));
            }
            if (m_videoRunning) RunNextVideo(0);
            return;
        }
        if (!item || !m_videoRunning)
        {
            // Stopped (or removed) while the job was being made: a new one goes again, a continued one stays paused.
            std::wstring const jobFile = job->Info().jobFile;
            job.reset();
            std::string ignored;
            if (!resumed) m_videoBackend->Discard(jobFile, true, ignored);
            if (item)
            {
                item->state = resumed ? ItemState::Paused : ItemState::Waiting;
                if (!resumed) item->video.jobFile.clear();
                RefreshRow(id);
            }
            UpdateUpscaleUi();
            return;
        }
        {
            item->video.jobFile = job->Info().jobFile;
            SetVideoModel(item->video, job->Info().frameFunction);
            SetVideoJobEncoding(item->video, job->Info());
            item->video.outWidth = job->Info().outWidth;
            item->video.outHeight = job->Info().outHeight;
            item->video.framesDone = job->Progress().framesDone;
            item->state = ItemState::Running;
            item->error.clear();
            m_videoJob = std::move(job);
            m_videoItem = id;
            m_videoJob->Start();
            RefreshVideoSources(id, true); // the player shows the output as it grows
        }
        StartVideoTimer(id);
    }

    void MainWindow::StartVideoTimer(uint64_t id)
    {
        QueueItem const* item = m_queue.Find(id);
        std::wstring const name = item ? ShortenMiddle(NameOf(item->path), kStatusName) : std::wstring(); // for the status line
        m_videoStopping = false;
        if (!m_videoTimer)
        {
            m_videoTimer = DispatcherQueue().CreateTimer();
            m_videoTimer.Interval(std::chrono::milliseconds(250));
            m_videoTimer.IsRepeating(true);
            m_videoTimer.Tick([weak = get_weak()](auto const&, auto const&) {
                if (auto self = weak.get()) self->OnVideoTimer();
            });
        }
        m_videoTimer.Start();
        RunStatusText().Text(StrF(L"RunStatusVideoStart", {name}));
        RefreshRow(id);
        UpdateUpscaleUi();
        UpdateSizesText();
    }

    // Four times a second while a job exists: its progress in its row, the status line and the taskbar, and what
    // follows when it ends.
    void MainWindow::OnVideoTimer()
    {
        if (!m_videoJob)
        {
            m_videoTimer.Stop();
            return;
        }
        uint64_t const id = m_videoItem;
        QueueItem* item = m_queue.Find(id);
        VideoJobProgress const p = m_videoJob->Progress();
        VideoJobState const state = m_videoJob->State();
        std::wstring const name = item ? ShortenMiddle(NameOf(item->path), kStatusName) : std::wstring(); // for the status line
        if (item)
        {
            item->video.framesDone = p.framesDone;
            item->video.framesTotal = p.framesTotal;
            if (p.framesPerSecond > 0) item->video.framesPerSecond = p.framesPerSecond;
            item->video.interrupted = p.interrupted;
        }
        double const fraction = p.framesTotal > 0 ? double(p.framesDone) / double(p.framesTotal) : 0.0;
        switch (state)
        {
        case VideoJobState::Ready:
        case VideoJobState::Running:
        case VideoJobState::Paused:
        {
            bool const paused = state == VideoJobState::Paused;
            if (item) item->state = paused ? ItemState::Paused : ItemState::Running;
            // The player reads the output from its first whole piece on: until then the job has nothing to open.
            if (auto s = m_videoSources.find(id); s != m_videoSources.end() && !s->second.after && p.framesDone > 0)
                if (auto out = m_videoJob->OpenOutput())
                {
                    out.reset();
                    RefreshVideoSources(id, true);
                }
            RunProgress().Value(fraction);
            if (auto tb = Taskbar())
            {
                tb->SetProgressState(m_hwnd, paused ? TBPF_PAUSED : TBPF_NORMAL);
                tb->SetProgressValue(m_hwnd, ULONGLONG(p.framesDone), ULONGLONG(std::max<int64_t>(1, p.framesTotal)));
            }
            // The other videos' estimates follow what this one measures (every two seconds).
            if (++m_videoTicks % 8 == 0) ReestimateVideos();
            std::wstring const done = std::to_wstring(p.framesDone), total = std::to_wstring(p.framesTotal);
            if (m_videoStopping) RunStatusText().Text(StrF(L"RunStatusVideoStopping", {name}));
            else if (paused) RunStatusText().Text(StrF(L"RunStatusVideoPaused", {name, done, total}));
            else if (p.framesPerSecond > 0 && p.framesTotal > p.framesDone)
                RunStatusText().Text(StrF(L"RunStatusVideo", {name, done, total, Rate(p.framesPerSecond), Duration(VideoSecondsLeft(p))}));
            // Every frame made: the encoder's last frames and the file's end are written.
            else if (p.framesTotal > 0 && p.framesDone >= p.framesTotal) RunStatusText().Text(StrF(L"RunStatusSaving", {name}));
            else RunStatusText().Text(StrF(L"RunStatusVideoStart", {name}));
            RefreshRow(id);
            UpdateVideoUi();
            return;
        }
        case VideoJobState::Stopped:
        {
            m_videoJob.reset();
            m_videoItem = 0;
            if (item) item->state = ItemState::Paused;
            RefreshVideoSources(id, true);
            RefreshRow(id);
            ReestimateVideos();
            FinishVideoRun(StrF(L"RunStatusVideoStopped", {name, std::to_wstring(p.framesDone), std::to_wstring(p.framesTotal)}));
            return;
        }
        case VideoJobState::Finished:
        {
            m_videoJob.reset(); // the player keeps the output it reads, now complete
            m_videoItem = 0;
            if (item)
            {
                item->state = ItemState::Saved;
                item->outputPath = p.outputPath;
                item->video.jobFile.clear();
                item->video.endedFragmented = p.interrupted && p.outputPath.size() > 4 &&
                                              _wcsicmp(p.outputPath.c_str() + p.outputPath.size() - 4, L".mp4") == 0;
                item->error.clear();
            }
            // A clip so short that its first whole piece came with the file's end: the player had nothing to open before.
            if (auto s = m_videoSources.find(id); s == m_videoSources.end() || !s->second.after) RefreshVideoSources(id, true);
            RefreshRow(id);
            RunStatusText().Text(StrF(L"RunStatusVideoDone", {name}));
            Announce(RunStatusText(), RunStatusText().Text());
            ReestimateVideos();
            // A video made in more than one session is a fragmented MP4: the offer to rewrite it as a standard one.
            if (p.interrupted && Ctx().settings.video.afterInterrupted == AfterInterrupted::Ask && p.outputPath.size() > 4 &&
                _wcsicmp(p.outputPath.c_str() + p.outputPath.size() - 4, L".mp4") == 0)
                OfferRewrite(p.outputPath);
            if (m_videoStopping) FinishVideoRun(L""); // Stop came when there was nothing left to stop: the run ends here
            else RunNextVideo(0);
            return;
        }
        case VideoJobState::Failed:
        {
            // The graphics device was lost in the job, and the model unloaded with it (Engine::StateChanged): the model loads
            // again, for the videos after this one and for Continue.
            bool const lost = m_modelState == ModelState::NotLoaded && m_videoBackend->NeedsModel();
            std::wstring const error = lost ? std::wstring(Str(L"VideoDeviceLost"))
                                            : ProblemMessage(m_videoJob->Problem(), m_videoJob->Error(), item ? &item->video : nullptr);
            bool const modelProblem = ModelProblem(m_videoJob->Problem());
            m_videoJob.reset();
            m_videoItem = 0;
            if (item)
            {
                item->state = (modelProblem || lost) && !item->video.jobFile.empty() ? ItemState::Paused : ItemState::Failed;
                item->error = error;
            }
            RefreshVideoSources(id, true);
            RefreshRow(id);
            RunStatusText().Text(StrF(L"RunStatusVideoFailed", {name, error}));
            Announce(RunStatusText(), RunStatusText().Text());
            if (lost) LoadSelectedModel();
            if (m_videoStopping) FinishVideoRun(L"");
            else RunNextVideo(0);
            return;
        }
        }
    }

    // A failed job's message: the window's own words where it knows the cause, naming the job's model where it has
    // one (`model`, VideoModelName), else the video module's.
    std::wstring MainWindow::ProblemMessage(VideoJobProblem problem, std::string const& error, VideoItem const* v) const
    {
        std::wstring const model = v ? VideoModelName(*v) : std::wstring();
        switch (problem)
        {
        case VideoJobProblem::NoModel: return std::wstring(model.empty() ? Str(L"VideoNoModel") : StrF(L"VideoNoModelNamed", {model}));
        case VideoJobProblem::ModelChanged: return std::wstring(model.empty() ? Str(L"VideoModelChanged") : StrF(L"VideoModelChangedNamed", {model}));
        case VideoJobProblem::OtherModel:
            // CannotResume also covers other settings or files with the same model: the module's words then, unless
            // it is the VAE's precision (a job is bound to the one of its first frame), which Settings > Engine changes.
            if (v && !v->modelFingerprint.empty() && v->modelFingerprint == ChosenModelKey())
            {
                std::string const now = CurrentVaePrecision() == VaePrecision::Bf16 ? "bf16" : "fp16";
                if (!v->jobVaePrecision.empty() && v->jobVaePrecision != now)
                    return std::wstring(StrF(L"VideoOtherVaePrecision", {VaePrecisionLabel(v->jobVaePrecision)}));
                return Wide(error);
            }
            if (model.empty()) return std::wstring(Str(L"VideoOtherModel"));
            return std::wstring(StrF(L"VideoOtherModelNamed", {model}));
        default: return Wide(error);
        }
    }

    void MainWindow::FinishVideoRun(hstring const& status)
    {
        if (!m_videoRunning) return;
        m_videoRunning = false;
        m_videoStopping = false;
        m_videoTried.clear();
        SetThreadExecutionState(ES_CONTINUOUS);
        RunProgress().Value(0);
        if (auto tb = Taskbar()) tb->SetProgressState(m_hwnd, TBPF_NOPROGRESS);
        if (!status.empty())
        {
            RunStatusText().Text(status);
            Announce(RunStatusText(), status);
        }
        if (GetForegroundWindow() != m_hwnd)
        {
            FLASHWINFO fi{sizeof(fi), m_hwnd, FLASHW_TRAY | FLASHW_TIMERNOFG, 0, 0};
            FlashWindowEx(&fi);
        }
        RefreshQueueRows();
        UpdateQueueSummary();
        UpdateVideoUi();
        RequestPreview();
    }

    // Stop: what is in hand is written; the item stays paused, to be continued (Upscale, or Continue on its row).
    void MainWindow::StopVideo()
    {
        if (!m_videoJob)
        {
            FinishVideoRun(Str(L"RunStatusCancelled"));
            return;
        }
        if (m_videoJob->State() == VideoJobState::Ready)
        {
            m_videoJob->Stop();
            OnVideoTimer();
            return;
        }
        m_videoStopping = true;
        m_videoJob->Stop();
        if (QueueItem const* item = m_queue.Find(m_videoItem)) RunStatusText().Text(StrF(L"RunStatusVideoStopping", {ShortenMiddle(NameOf(item->path), kStatusName)}));
        UpdateVideoUi();
    }

    // ---- Pause, Continue, Cancel ------------------------------------------------------------------------------------

    void MainWindow::OnPauseVideoClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (!m_videoJob || m_videoStopping) return;
        if (m_videoJob->State() == VideoJobState::Paused) m_videoJob->Start();
        else m_videoJob->Pause();
        OnVideoTimer();
    }

    void MainWindow::ContinueVideo(uint64_t id)
    {
        QueueItem const* item = m_queue.Find(id);
        if (!item || item->kind != ItemKind::Video || item->state != ItemState::Paused) return;
        if (PictureRun())
        {
            ShowMessage(Str(m_remoteRunning ? L"RemoteVideoLater" : L"VideoAfterPictures"), InfoBarSeverity::Informational);
            return;
        }
        if (m_videoJob && m_videoItem != id && m_videoJob->State() == VideoJobState::Running)
        {
            ShowMessage(Str(L"VideoOtherRunning"), InfoBarSeverity::Informational);
            return;
        }
        StartVideoRun(id);
    }

    // Cancel (beside Upscale, on the row, in the row's menu): asked first in a dialog.
    winrt::fire_and_forget MainWindow::AskCancelVideoJob(uint64_t id)
    {
        auto strong = get_strong();
        QueueItem const* item = m_queue.Find(id);
        if (!item || item->video.jobFile.empty()) co_return;
        if (m_videoJob && m_videoItem == id && m_videoJob->State() == VideoJobState::Running) co_return;
        ContentDialog dialog;
        dialog.XamlRoot(Content().XamlRoot());
        dialog.RequestedTheme(RootGrid().RequestedTheme());
        if (auto style = Application::Current().Resources().TryLookup(box_value(L"DefaultContentDialogStyle")))
            dialog.Style(style.as<Microsoft::UI::Xaml::Style>());
        dialog.Title(box_value(Str(L"CancelJobTitle")));
        dialog.Content(box_value(Str(L"CancelJobAsk")));
        dialog.PrimaryButtonText(Str(L"CancelJobYes"));
        dialog.CloseButtonText(Str(L"CancelJobNo"));
        dialog.DefaultButton(ContentDialogButton::Close);
        ContentDialogResult result = ContentDialogResult::None;
        try
        {
            result = co_await dialog.ShowAsync();
        }
        catch (hresult_error const&)
        {
            co_return; // another dialog is open
        }
        if (result == ContentDialogResult::Primary) CancelVideoJob(id);
    }

    // The job ends: its job file is deleted, the part made so far stays and takes the output's name when that is free.
    // The item waits again, from the start, with the settings of now; its next output takes the next free number.
    void MainWindow::CancelVideoJob(uint64_t id)
    {
        QueueItem* q = m_queue.Find(id);
        if (!q || q->video.jobFile.empty()) return;
        if (m_videoJob && m_videoItem == id)
        {
            if (m_videoJob->State() == VideoJobState::Running) return;
            m_videoJob->Stop(); // what is in hand is written and the output closed
            m_videoJob->Wait(15);
            m_videoJob.reset();
            m_videoItem = 0;
            FinishVideoRun(Str(L"RunStatusCancelled"));
        }
        VideoJobInfo info;
        std::string error;
        bool const known = m_videoBackend->Inspect(q->video.jobFile, info, error);
        // The player lets go of the partial output before it is renamed.
        if (auto s = m_videoSources.find(id); s != m_videoSources.end())
        {
            s->second.after = nullptr;
            ReopenPlayer(id);
        }
        if (!m_videoBackend->Discard(q->video.jobFile, false, error))
        {
            ShowMessage(hstring(Wide(error)), InfoBarSeverity::Error);
            return;
        }
        std::wstring kept;
        if (known && !info.partialPath.empty() && Exists(info.partialPath))
        {
            kept = info.partialPath;
            if (!info.spec.output.empty() && !Exists(info.spec.output) && MoveFileExW(info.partialPath.c_str(), info.spec.output.c_str(), 0))
                kept = info.spec.output;
        }
        q->video.jobFile.clear();
        q->video.framesDone = 0;
        q->video.interrupted = false;
        q->video.modelFingerprint.clear();
        q->video.modelHeadline.clear();
        q->video.jobCreativity = -1;
        q->video.jobVaePrecision.clear();
        q->video.jobOwnTones = false;
        q->video.jobEncodeKnown = false;
        q->video.jobEncodingNote.clear();
        q->error.clear();
        q->state = ItemState::Waiting;
        if (q->video.probed)
        {
            q->video.mode = Ctx().settings.video.mode;
            PlanVideoItem(*q);
            RefreshVideoSources(id, true);
        }
        else ProbeVideos(); // a job that could not be read: its source is read again
        RefreshRow(id);
        UpdateQueueSummary();
        UpdateVideoUi();
        UpdateUpscaleUi();
        if (!kept.empty()) ShowMessage(StrF(L"VideoJobCancelled", {NameOf(kept)}), InfoBarSeverity::Informational);
    }

    uint64_t MainWindow::RowIdOf(IInspectable const& sender)
    {
        if (auto element = sender.try_as<FrameworkElement>())
            if (auto row = element.DataContext().try_as<SRUpscale::QueueRow>()) return row.Id();
        return 0;
    }

    void MainWindow::OnRowContinueClick(IInspectable const& sender, RoutedEventArgs const&) { ContinueVideo(RowIdOf(sender)); }
    void MainWindow::OnRowDiscardClick(IInspectable const& sender, RoutedEventArgs const&) { AskCancelVideoJob(RowIdOf(sender)); }
    void MainWindow::OnQueueContinueClick(IInspectable const&, RoutedEventArgs const&) { ContinueVideo(m_menuItemId); }
    void MainWindow::OnQueueDiscardClick(IInspectable const&, RoutedEventArgs const&) { AskCancelVideoJob(m_menuItemId); }
    void MainWindow::OnCancelJobClick(IInspectable const&, RoutedEventArgs const&) { AskCancelVideoJob(m_current); }
    void MainWindow::OnQueueRewriteClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (QueueItem const* item = m_queue.Find(m_menuItemId); item && OffersRewrite(*item, Exists(item->outputPath))) RewriteVideo(item->outputPath);
    }

    // ---- the rewrite of an interrupted MP4 ----------------------------------------------------------------------------

    void MainWindow::OfferRewrite(std::wstring const& path)
    {
        ShowMessageActions(StrF(L"VideoRewriteAsk", {NameOf(path)}), InfoBarSeverity::Informational,
                           {{Str(L"VideoRewriteYes"), [this, path] { RewriteVideo(path); }},
                            {Str(L"VideoRewriteNo"), [this] { MessageBar().IsOpen(false); }}});
    }

    void MainWindow::RewriteVideo(std::wstring const& path)
    {
        ShowMessage(StrF(L"VideoRewriting", {NameOf(path)}), InfoBarSeverity::Informational);
        // The player lets go of the file, which the rewrite replaces, and reads it again afterwards.
        uint64_t owner = 0;
        for (auto const& q : m_queue.Items())
            if (q.kind == ItemKind::Video && q.outputPath == path) owner = q.id;
        if (auto s = m_videoSources.find(owner); owner && s != m_videoSources.end())
        {
            s->second.after = nullptr;
            ReopenPlayer(owner);
        }
        if (QueueItem* o = m_queue.Find(owner)) o->video.rewriting = true; // the row's action waits for it
        ++m_rewrites->running;
        [](std::shared_ptr<VideoBackend> backend, std::wstring path, uint64_t owner, std::shared_ptr<RewriteState> state, weak_ref<MainWindow> weak,
           Microsoft::UI::Dispatching::DispatcherQueue dispatcher) -> fire_and_forget {
            co_await resume_background();
            std::string error;
            bool const ok = backend->RewriteAsStandardMp4(path, [state](double) { return !state->cancel; }, error);
            --state->running;
            dispatcher.TryEnqueue([weak, path, ok, error, owner] {
                auto self = weak.get();
                if (!self || self->m_closing) return;
                if (QueueItem* o = self->m_queue.Find(owner))
                {
                    o->video.rewriting = false;
                    if (ok) o->video.endedFragmented = false; // a standard MP4 now; a failed or cancelled one may be tried again
                }
                if (owner) self->RefreshVideoSources(owner, true);
                if (ok) self->ShowMessage(StrF(L"VideoRewritten", {NameOf(path)}), InfoBarSeverity::Success);
                else self->ShowMessage(StrF(L"VideoRewriteFailed", {NameOf(path), Wide(error)}), InfoBarSeverity::Error);
            });
        }(m_videoBackend, path, owner, m_rewrites, get_weak(), DispatcherQueue());
    }

    // ---- the options pane --------------------------------------------------------------------------------------------

    // The Videos group: the size list (with a video current, its pixel sizes; without one, the plain names), Quality,
    // how the file is written, and for a job already started what it keeps. Also the Pause button while a job exists.
    void MainWindow::UpdateVideoUi()
    {
        UpdateEjectUi();
        bool const jobShown = m_videoJob != nullptr;
        PauseVideoButton().Visibility(jobShown ? Visibility::Visible : Visibility::Collapsed);
        if (jobShown)
        {
            bool const paused = m_videoJob->State() == VideoJobState::Paused;
            hstring const label = Str(paused ? L"ContinueVideo" : L"PauseVideo");
            if (PauseVideoText().Text() != label)
            {
                PauseVideoText().Text(label);
                Automation::AutomationProperties::SetName(PauseVideoButton(), label);
                ToolTipService::SetToolTip(PauseVideoButton(), box_value(Str(paused ? L"ContinueVideoTip" : L"PauseVideoTip")));
            }
            PauseVideoButton().IsEnabled(!m_videoStopping);
        }
        // Cancel beside Upscale: the video shown has an unfinished job that is not running.
        {
            QueueItem const* shown = m_queue.Find(m_current);
            bool const cancellable = shown && shown->kind == ItemKind::Video && !shown->video.jobFile.empty() && shown->state == ItemState::Paused &&
                                     m_videoCreating != shown->id && !(m_videoStopping && m_videoItem == shown->id);
            CancelJobButton().Visibility(cancellable ? Visibility::Visible : Visibility::Collapsed);
        }

        QueueItem const* item = m_queue.Find(m_current);
        bool const video = item && item->kind == ItemKind::Video && item->video.probed;
        bool const fixed = video && (!item->video.jobFile.empty() || item->state == ItemState::Running);
        auto f = video ? m_videoFacts.find(item->id) : m_videoFacts.end();
        VideoMode const mode = video ? item->video.mode : Ctx().settings.video.mode;
        auto const& v = Ctx().settings.video;
        // What a job started now gets: the settings resolved for this video's streams, then checked against the size.
        ResolvedVideo const asked = ResolveVideo(v, Ctx().videoEncoders, f != m_videoFacts.end() ? f->second.streams : SourceStreams{});
        m_settingVideoMode = true;
        auto items = VideoModeCombo().Items();
        if (items.Size() != std::size(kModes))
        {
            items.Clear();
            for (size_t i = 0; i < std::size(kModes); ++i) items.Append(box_value(hstring()));
        }
        for (uint32_t i = 0; i < std::size(kModes); ++i)
        {
            std::wstring const name(Str(ModeKey(kModes[i])));
            int32_t w = 0, h = 0;
            hstring text;
            if (!video) text = hstring(name);
            else if (f != m_videoFacts.end() && m_videoBackend->PlanSize(f->second, kModes[i], w, h))
                // Still offered when the encoder cannot write it: the item, the row and the pane say so.
                text = StrF(!fixed && asked.ok && !m_videoBackend->CheckSize(f->second, kModes[i], asked).ok ? L"VideoModeItemTooLarge" : L"VideoModeItem",
                            {name, std::to_wstring(w), std::to_wstring(h)});
            else text = StrF(L"VideoModeUnavailable", {name});
            if (unbox_value<hstring>(items.GetAt(i)) != text) items.SetAt(i, box_value(text));
        }
        int32_t const index = int32_t(std::find(std::begin(kModes), std::end(kModes), mode) - std::begin(kModes));
        if (VideoModeCombo().SelectedIndex() != index) VideoModeCombo().SelectedIndex(index);
        VideoModeCombo().IsEnabled(!fixed);
        if (VideoQualityCombo().SelectedIndex() != int32_t(v.quality)) VideoQualityCombo().SelectedIndex(int32_t(v.quality));
        m_settingVideoMode = false;
        hstring const qualityNote = Str(v.quality == VideoQuality::Small      ? L"VideoQualityNoteSmall"
                                        : v.quality == VideoQuality::Balanced ? L"VideoQualityNoteBalanced"
                                        : v.quality == VideoQuality::Highest  ? L"VideoQualityNoteHighest"
                                                                              : L"VideoQualityNoteHigh");
        if (unbox_value_or<hstring>(ToolTipService::GetToolTip(VideoQualityCombo()), L"") != qualityNote)
            ToolTipService::SetToolTip(VideoQualityCombo(), box_value(qualityNote));

        // "H.264, 8-bit, MP4, NVIDIA encoder": what will really be used. A started job: what it was made with. Else
        // what a job started now gets at the size chosen: H.265 when the chosen H.264 encoder cannot hold the size,
        // with the reason below; a size nothing chosen can write, the module's message on what to choose.
        ResolvedVideo r = asked;
        std::wstring note;
        bool refused = false;
        if (fixed && item->video.jobEncodeKnown)
        {
            r = item->video.jobEncode;
            r.ok = true;
            note = item->video.jobEncodingNote;
        }
        else if (video && item->video.outWidth <= 0 && !item->video.planRefusal.empty())
        {
            // The size chosen is not possible for this video at all: the module's reason and what to choose.
            refused = true;
            note = item->video.planRefusal;
        }
        else if (video && f != m_videoFacts.end() && asked.ok)
        {
            VideoSizeCheck const c = m_videoBackend->CheckSize(f->second, mode, asked);
            r = c.encode;
            refused = !c.ok;
            note = Wide(refused ? c.refusal : c.note);
        }
        VideoEncodingNote().Text(note);
        VideoEncodingNote().Visibility(note.empty() ? Visibility::Collapsed : Visibility::Visible);
        // A style, not a brush: a brush looked up here is that of Windows' theme, not of the one chosen in the window.
        VideoEncodingNote().Style(Application::Current()
                                      .Resources()
                                      .Lookup(box_value(refused ? L"CriticalCaptionStyle" : L"SecondaryCaptionStyle"))
                                      .as<Microsoft::UI::Xaml::Style>());
        if (!r.ok) VideoEncodingText().Text(Str(L"VideoEncodingNone"));
        else
        {
            std::wstring const codec = r.codec == VideoCodec::H265 ? std::wstring(StrF(L"VideoCodecNameH265", {std::to_wstring(r.bitDepth)}))
                                                                   : std::wstring(Str(L"VideoCodecNameH264"));
            std::wstring const container(Str(v.container == VideoContainer::Automatic && f == m_videoFacts.end() ? L"VideoContainerAutomatic"
                                             : r.container == VideoContainer::Mkv                               ? L"VideoContainerMkv"
                                                                                                                : L"VideoContainerMp4"));
            std::wstring const encoder(Str(r.encoder == VideoEncoder::Windows ? L"VideoEncoderWindows" : L"VideoEncoderNvidia"));
            VideoEncodingText().Text(StrF(L"VideoEncodingLine", {codec, container, encoder}));
        }

        // A started job keeps its size, Creativity and model.
        hstring kept;
        if (fixed)
        {
            std::wstring const model = VideoModelName(item->video);
            kept = item->video.jobCreativity >= 0 && !model.empty()
                       ? StrF(L"VideoJobKeeps", {std::to_wstring(item->video.jobCreativity), model, VaePrecisionLabel(item->video.jobVaePrecision)})
                       : Str(L"VideoModeKept");
        }
        VideoModeNote().Text(kept);
        VideoModeNote().Visibility(fixed ? Visibility::Visible : Visibility::Collapsed);
        UpdatePaneSummaries();
    }

    int32_t MainWindow::VideoCreativity() const { return Ctx().settings.options.creativity; }

    void MainWindow::OnVideoQualityChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_settingVideoMode || m_loading) return;
        int32_t const i = VideoQualityCombo().SelectedIndex();
        if (i < 0 || i > 3) return;
        Ctx().settings.video.quality = static_cast<VideoQuality>(i); // for jobs started from now on
        UpdateVideoUi();
    }

    void MainWindow::OnVideoEncodingClick(IInspectable const&, RoutedEventArgs const&) { OpenSettings(false, true); }

    // ---- the groups ------------------------------------------------------------------------------------------------

    namespace
    {
        // The header a group's template makes (PaneGroupStyle in MainWindow.xaml).
        Control GroupHeader(DependencyObject const& root)
        {
            int32_t const n = Media::VisualTreeHelper::GetChildrenCount(root);
            for (int32_t i = 0; i < n; ++i)
            {
                auto child = Media::VisualTreeHelper::GetChild(root, i);
                if (auto fe = child.try_as<FrameworkElement>(); fe && fe.Name() == L"ExpanderHeader") return fe.as<Control>();
                if (auto found = GroupHeader(child)) return found;
            }
            return nullptr;
        }

        bool Inside(DependencyObject element, DependencyObject const& ancestor)
        {
            for (; element; element = Media::VisualTreeHelper::GetParent(element))
                if (element == ancestor) return true;
            return false;
        }
    }

    // On a change of the queue's kinds (pictures, videos, both, none) the groups open and close by the rule; between
    // such changes they stay as the user left them.
    void MainWindow::ApplyPaneGroupRule()
    {
        bool pictures = false, videos = false;
        for (auto const& q : m_queue.Items()) (q.kind == ItemKind::Video ? videos : pictures) = true;
        QueueKinds const now = KindsOf(pictures, videos);
        QueueKinds const before = static_cast<QueueKinds>(m_queueKinds);
        m_queueKinds = int(now);
        auto const open = GroupsForQueue(before, now);
        if (!open) return;
        auto set = [&](Expander const& group, bool expanded) {
            if (group.IsExpanded() == expanded) return;
            // At start (unfinished jobs listed before the window shows) there is no XamlRoot and no focus to move.
            DependencyObject focused{nullptr};
            if (!expanded)
                if (auto root = Content() ? Content().XamlRoot() : nullptr)
                    focused = Input::FocusManager::GetFocusedElement(root).try_as<DependencyObject>();
            bool const hadFocus = focused && Inside(focused, group);
            group.IsExpanded(expanded);
            if (hadFocus)
                if (auto header = GroupHeader(group)) header.Focus(FocusState::Programmatic); // not lost with the rows it hid
        };
        set(VideosGroup(), open->videos);
        set(StillsGroup(), open->stills);
    }

    void MainWindow::OnPaneGroupExpanding(Expander const&, ExpanderExpandingEventArgs const&)
    {
        if (m_loading) return;
        // Expanding comes before IsExpanded is read back by the summaries: post the update.
        DispatcherQueue().TryEnqueue([weak = get_weak()] {
            if (auto self = weak.get()) self->UpdatePaneSummaries();
        });
    }

    void MainWindow::OnPaneGroupCollapsed(Expander const&, ExpanderCollapsedEventArgs const&)
    {
        if (!m_loading) UpdatePaneSummaries();
    }

    // A closed group's header says what it applies ("Full HD, High"; "2x"); an open one shows its rows instead.
    void MainWindow::UpdatePaneSummaries()
    {
        auto& s = Ctx().settings;
        s.videosOpen = VideosGroup().IsExpanded();
        s.stillsOpen = StillsGroup().IsExpanded();
        QueueItem const* item = m_queue.Find(m_current);
        VideoMode const mode = item && item->kind == ItemKind::Video ? item->video.mode : s.video.mode;
        static wchar_t const* const kQuality[] = {L"VideoQualitySmall/Content", L"VideoQualityBalanced/Content", L"VideoQualityHigh/Content",
                                                  L"VideoQualityHighest/Content"};
        VideosSummaryText().Text(s.videosOpen ? hstring()
                                              : StrF(L"VideosSummary", {std::wstring(Str(ModeKey(mode))),
                                                                        std::wstring(Str(kQuality[std::clamp(int(s.video.quality), 0, 3)]))}));
        UpscaleOptions const o = InEffect();
        StillsSummaryText().Text(s.stillsOpen ? hstring()
                                 : o.resize.mode == ResizeMode::Auto || o.scaleAuto ? Str(L"StillsSummaryAuto")
                                 : EarlierPasses(o) > 0 ? StrF(L"StillsSummaryPasses", {std::to_wstring(o.scale), std::to_wstring(EarlierPasses(o) + 1)})
                                                                     : StrF(L"StillsSummaryScale", {std::to_wstring(o.twice ? 16 : o.scale)}));
    }

    void MainWindow::OnVideoModeChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_settingVideoMode) return;
        int32_t const index = VideoModeCombo().SelectedIndex();
        if (index < 0 || index >= int32_t(std::size(kModes))) return;
        QueueItem* item = m_queue.Find(m_current);
        if (!item || item->kind != ItemKind::Video)
        {
            // No video current: the size for videos not started yet, those in the queue and those to come.
            Ctx().settings.video.mode = kModes[index];
            for (auto const& q : m_queue.Items())
                if (q.kind == ItemKind::Video && q.video.jobFile.empty() && q.state != ItemState::Running && q.state != ItemState::Saved)
                    if (QueueItem* v = m_queue.Find(q.id))
                    {
                        v->video.mode = kModes[index];
                        PlanVideoItem(*v);
                        RefreshRow(v->id);
                    }
            UpdateRunEstimate();
            UpdateVideoUi();
            return;
        }
        if (!item->video.jobFile.empty() || item->state == ItemState::Running)
        {
            UpdateVideoUi(); // a job keeps the size it was started with
            return;
        }
        item->video.mode = kModes[index];
        Ctx().settings.video.mode = kModes[index]; // the next video starts with it
        PlanVideoItem(*item);
        RefreshRow(item->id);
        UpdateSizesText();
        UpdateRunEstimate();
        UpdateVideoUi();
    }
}
