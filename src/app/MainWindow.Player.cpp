// The video player in the viewer (video plan, work package A2): a video item's frames, the timeline under the
// picture, play and pause, seek and single-frame steps.
//
// Inside the processed range the "before" and "after" frames are drawn as a stream (ViewRenderer::SetStreamFrames),
// paired by timestamp by VideoPlayer. Elsewhere the frame shown is a still: it becomes the viewer's picture (m_image)
// and, through PrepareJob, the engine's source for this item, and its "after" side is upscaled on demand by the preview
// exactly as for a photo. A still and the stream are shown at the same size (the output's), so zoom and pan carry over.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "ModuleVideo.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        constexpr double kThumbWidth = 18; // the timeline slider's thumb: the track runs from half of it to half of it

        double NowSeconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

        // A copy of a frame as a picture for the viewer (its pyramid).
        std::shared_ptr<ImagePyramid> PyramidOf(HostImage const& frame)
        {
            auto pyramid = std::make_shared<ImagePyramid>();
            pyramid->levels.emplace_back();
            HostImage& level = pyramid->levels[0];
            if (!level.Allocate(frame.w, frame.h)) return nullptr;
            for (uint32_t y = 0; y < frame.h; ++y) std::memcpy(level.Row(y), frame.Row(y), size_t(frame.w) * 4);
            if (!BuildPyramid(*pyramid, 512, [] { return false; })) return nullptr;
            return pyramid;
        }

        // SRUP_PLAYER_LOG = a file: each pair shown is written to it (the time, the numbers read from numbered test
        // frames, whether it is processed and playing), to check the player in the running app.
        void LogPair(VideoPlayer const& player)
        {
            static std::wstring const path = [] {
                wchar_t buffer[1024];
                DWORD const n = GetEnvironmentVariableW(L"SRUP_PLAYER_LOG", buffer, DWORD(std::size(buffer)));
                return n > 0 && n < std::size(buffer) ? std::wstring(buffer, n) : std::wstring();
            }();
            if (path.empty()) return;
            FILE* f = nullptr;
            if (_wfopen_s(&f, path.c_str(), L"a") != 0 || !f) return;
            VideoPlayer::Pair const& p = player.Current();
            int64_t const b = p.before.Empty() ? -2 : ReadFrameNumber(*p.before.image);
            int64_t const a = p.after.Empty() ? -2 : ReadFrameNumber(*p.after.image);
            fprintf(f, "%.4f before_pts=%lld after_pts=%lld before_no=%lld after_no=%lld processed=%d playing=%d processed_s=%.3f\n", NowSeconds(),
                    p.before.pts, p.after.Empty() ? -1LL : p.after.pts, b, a, int(p.processed), int(player.Playing()), player.ProcessedSeconds());
            fclose(f);
        }

        // A test output's processed part at `seconds` of video: whole frames, the last one readable.
        void SetProcessed(TestSourceBase& out, double seconds)
        {
            FrameSourceInfo const& info = out.Info();
            int64_t const frames = int64_t(std::floor(std::max(0.0, seconds) * info.frameRate + 1e-9));
            if (frames >= info.frameCount) out.SetReadableUntil(out.LastPts(), false);
            else if (frames <= 0) out.SetReadableUntil(kNoPts, true);
            else out.SetReadableUntil(info.startPts + frames - 1, true); // test sources: one timestamp unit per frame
        }
    }

    // ---- opening and closing -------------------------------------------------------------------------------------

    void MainWindow::OpenPlayer(uint64_t id)
    {
        if (!m_renderer) return;
        if (m_playerItem == id && m_player)
        {
            UpdatePlayerUi();
            return;
        }
        ClosePlayer();
        ++*m_decodeGeneration; // a picture still being decoded is not shown
        ClearTouchView(); // of a photo that was removed: the video had its place already
        m_image = nullptr;
        m_imageId = 0;
        m_renderer->SetSource(nullptr);
        ViewerMessage().Visibility(Visibility::Collapsed);
        if (!m_videoSources.count(id)) RefreshVideoSources(id, false);
        auto it = m_videoSources.find(id);
        if (it == m_videoSources.end() || !it->second.before)
        {
            UpdateSizesText();
            return;
        }
        m_player = std::make_unique<VideoPlayer>(it->second.before, it->second.after);
        m_playerItem = id;
        m_playerSerial = 0;
        m_processedShown = -1;
        FrameSourceInfo const& info = m_player->Info();
        m_sizeById[id] = {uint32_t(info.width), uint32_t(info.height)};
        if (m_divider) m_divider->Position(0.5);
        VideoBar().Visibility(Visibility::Visible);
        if (!m_playerTimer)
        {
            m_playerTimer = DispatcherQueue().CreateTimer();
            m_playerTimer.Interval(std::chrono::milliseconds(100));
            m_playerTimer.IsRepeating(true);
            m_playerTimer.Tick([weak = get_weak()](auto const&, auto const&) {
                if (auto self = weak.get()) self->OnPlayerTimer();
            });
        }
        m_playerTimer.Start();
        StartPlayerTicks(); // the first frame
        UpdateSizesText();
        UpdatePlayerUi();
    }

    void MainWindow::ClosePlayer()
    {
        if (m_playerTicking) Media::CompositionTarget::Rendering(m_playerTickToken);
        m_playerTicking = false;
        m_playPending = false;
        if (m_playerTimer) m_playerTimer.Stop();
        if (!m_player && m_playerItem == 0) return;
        LeaveStill();
        uint64_t const id = m_playerItem;
        m_player.reset(); // stops its reading thread
        m_playerItem = 0;
        m_playerSerial = 0;
        if (m_renderer)
        {
            m_renderer->ClearStream();
            if (m_imageId == id)
            {
                m_image = nullptr;
                m_imageId = 0;
                m_renderer->SetSource(nullptr);
            }
        }
        VideoBar().Visibility(Visibility::Collapsed);
    }

    // ---- what is shown -------------------------------------------------------------------------------------------

    void MainWindow::OnPlayerChanged()
    {
        if (!m_player) return;
        m_playerSerial = m_player->Serial();
        LogPair(*m_player);
        VideoPlayer::Pair const& pair = m_player->Current();
        if (pair.before.Empty()) return;
        if (!pair.after.Empty()) ShowStream(pair);
        else ShowStill(pair.before);
        UpdatePlayerUi();
    }

    // Inside the processed range: the two frames as they are.
    void MainWindow::ShowStream(VideoPlayer::Pair const& pair)
    {
        LeaveStill();
        bool const was = m_renderer->Streaming();
        m_renderer->SetStreamFrames(pair.before.image, pair.after.image);
        if (!was)
        {
            m_image = nullptr;
            m_imageId = 0;
            m_renderer->SetSource(nullptr);
        }
        HostImage const& a = *pair.after.image;
        if (!was || a.w != m_view.imageW || a.h != m_view.imageH) UpdateViewerGeometry();
        else RequestRender();
    }

    // Outside the processed range: the frame as a picture of its own, its "after" side made on demand.
    void MainWindow::ShowStill(VideoFrame const& frame)
    {
        if (m_renderer->Streaming()) m_renderer->ClearStream();
        if (frame.pts == m_stillPts && m_image && m_imageId == m_playerItem)
        {
            RequestRender();
            return;
        }
        LeaveStill();
        auto pyramid = PyramidOf(*frame.image);
        if (!pyramid) return;
        m_stillPts = frame.pts; // JobKey() now names this frame: its job is made for it alone
        m_image = std::move(pyramid);
        m_imageId = m_playerItem;
        m_renderer->SetSource(m_image);
        m_sizeById[m_playerItem] = {m_image->Width(), m_image->Height()};
        m_previewFocusSet = false;
        UpdateSizesText(); // the geometry and the "after" side
        RequestPreview();
    }

    // Forgets the still shown: its preview stops and its job goes (each frame has its own).
    void MainWindow::LeaveStill()
    {
        if (m_stillPts == kNoPts) return;
        if (m_previewItem == m_playerItem) StopPreview();
        m_work.erase(m_playerItem);
        m_stillPts = kNoPts;
        m_afterSignature.clear();
        ResyncAfter();
    }

    // ---- controls ------------------------------------------------------------------------------------------------

    std::wstring MainWindow::PlayerTime(double seconds) const
    {
        int64_t const cs = std::llround(std::max(0.0, seconds) * 100);
        int64_t const h = cs / 360000, m = cs / 6000 % 60, s = cs / 100 % 60, c = cs % 100;
        wchar_t text[48];
        if (h > 0) swprintf_s(text, L"%lld:%02lld:%02lld.%02lld", h, m, s, c);
        else swprintf_s(text, L"%lld:%02lld.%02lld", m, s, c);
        return text;
    }

    void MainWindow::UpdatePlayerUi()
    {
        if (!m_player) return;
        bool const playing = m_player->Playing();
        PlayIcon().Glyph(playing ? L"\uE769" : L"\uE768");
        ToolTipService::SetToolTip(PlayButton(), box_value(Str(playing ? L"PlayerPause" : L"PlayerPlay")));
        Automation::AutomationProperties::SetName(PlayButton(), Str(playing ? L"PlayerPauseName" : L"PlayerPlayName"));
        PlayButton().IsEnabled(playing || m_player->ProcessedSeconds() > 0);
        UpdateTimeline();
    }

    void MainWindow::UpdateTimeline()
    {
        if (!m_player) return;
        double const duration = m_player->DurationSeconds(), position = m_player->PositionSeconds();
        double const processed = m_player->ProcessedSeconds();
        auto slider = TimelineSlider();
        m_settingTimeline = true;
        slider.Maximum(std::max(duration, 0.001));
        if (std::abs(slider.Value() - position) > 1e-6) slider.Value(position);
        m_settingTimeline = false;
        double const track = std::max(0.0, slider.ActualWidth() - kThumbWidth);
        TimelineProcessed().Width(duration > 0 ? track * std::clamp(processed / duration, 0.0, 1.0) : 0.0);
        double const frame = m_player->FrameSeconds();
        int64_t const index = m_player->Current().before.Empty() ? 0 : std::llround(position / frame) + 1;
        TimelineText().Text(StrF(L"PlayerPosition", {std::to_wstring(index), PlayerTime(position), PlayerTime(duration)}));
        if (processed != m_processedShown)
        {
            m_processedShown = processed;
            hstring const note = processed <= 0 ? Str(L"PlayerProcessedNone")
                                 : processed >= duration - 1e-9 ? Str(L"PlayerProcessedAll")
                                                                : StrF(L"PlayerProcessedUpTo", {PlayerTime(processed)});
            ToolTipService::SetToolTip(TimelineHost(), box_value(note));
            Automation::AutomationProperties::SetHelpText(slider, note);
            PlayButton().IsEnabled(m_player->Playing() || processed > 0);
        }
    }

    void MainWindow::TogglePlay()
    {
        if (!m_player) return;
        if (m_player->Playing())
        {
            m_player->Pause();
            m_playPending = false;
        }
        else if (m_player->Busy()) m_playPending = true;
        else if (!m_player->Play(NowSeconds()) && m_player->Current().processed)
        {
            // At the end of the processed part: from its start again.
            m_player->Seek(0);
            m_playPending = true;
        }
        StartPlayerTicks();
        UpdatePlayerUi();
    }

    void MainWindow::StepFrame(int direction)
    {
        if (!m_player) return;
        m_playPending = false;
        m_player->Step(direction);
        StartPlayerTicks();
        UpdatePlayerUi();
    }

    void MainWindow::SeekTo(double seconds)
    {
        if (!m_player) return;
        m_playPending = false;
        m_player->Seek(seconds);
        StartPlayerTicks();
        UpdatePlayerUi();
    }

    void MainWindow::OnPlayClick(IInspectable const&, RoutedEventArgs const&) { TogglePlay(); }

    void MainWindow::OnFrameStepClick(IInspectable const& sender, RoutedEventArgs const&)
    {
        StepFrame(unbox_value<hstring>(sender.as<FrameworkElement>().Tag()) == L"-1" ? -1 : 1);
    }

    void MainWindow::OnTimelineValueChanged(IInspectable const&, Primitives::RangeBaseValueChangedEventArgs const& e)
    {
        if (m_settingTimeline || !m_player) return;
        SeekTo(e.NewValue());
    }

    // On the timeline the arrow keys step one frame exactly (the slider's own steps are in seconds).
    void MainWindow::OnTimelineKeyDown(IInspectable const&, Input::KeyRoutedEventArgs const& e)
    {
        switch (e.Key())
        {
        case Windows::System::VirtualKey::Left:
        case Windows::System::VirtualKey::Down: StepFrame(-1); break;
        case Windows::System::VirtualKey::Right:
        case Windows::System::VirtualKey::Up: StepFrame(1); break;
        case Windows::System::VirtualKey::Space: TogglePlay(); break;
        default: return;
        }
        e.Handled(true);
    }

    void MainWindow::OnTimelineSizeChanged(IInspectable const&, SizeChangedEventArgs const&) { UpdateTimeline(); }

    // The viewer's keys for a video (MainWindow.Viewer.cpp asks first): Space plays and pauses, Left and Right (also
    // comma and period) step one frame, Home and End go to the first and the last frame. Shift with an arrow pans.
    bool MainWindow::PlayerKeyDown(Windows::System::VirtualKey key, bool shift)
    {
        if (!m_player) return false;
        switch (static_cast<int>(key))
        {
        case VK_SPACE: TogglePlay(); return true;
        case VK_LEFT:
            if (shift) return false;
            [[fallthrough]];
        case VK_OEM_COMMA: StepFrame(-1); return true;
        case VK_RIGHT:
            if (shift) return false;
            [[fallthrough]];
        case VK_OEM_PERIOD: StepFrame(1); return true;
        case VK_HOME: SeekTo(0); return true;
        case VK_END: SeekTo(std::max(0.0, m_player->DurationSeconds() - m_player->FrameSeconds() / 2)); return true;
        default: return false;
        }
    }

    // ---- the clock ---------------------------------------------------------------------------------------------------

    // Once per drawn frame while the player plays or works on a seek or step.
    void MainWindow::StartPlayerTicks()
    {
        if (m_playerTicking || !m_player) return;
        m_playerTicking = true;
        m_playerTickToken = Media::CompositionTarget::Rendering([weak = get_weak()](auto const&, auto const&) {
            if (auto self = weak.get()) self->OnPlayerTick();
        });
    }

    void MainWindow::OnPlayerTick()
    {
        if (!m_player)
        {
            if (m_playerTicking) Media::CompositionTarget::Rendering(m_playerTickToken);
            m_playerTicking = false;
            return;
        }
        bool const changed = m_player->Tick(NowSeconds());
        if (m_player->Serial() != m_playerSerial) OnPlayerChanged();
        else if (changed) UpdatePlayerUi();
        if (m_playPending && !m_player->Busy())
        {
            m_playPending = false;
            m_player->Play(NowSeconds());
            UpdatePlayerUi();
        }
        if (!m_player->Playing() && !m_player->Busy() && !m_playPending)
        {
            Media::CompositionTarget::Rendering(m_playerTickToken);
            m_playerTicking = false;
        }
    }

    // Ten times a second while a video is shown: the processed part on the timeline as it grows, and a still that the
    // processed part has reached is shown again from the output.
    void MainWindow::OnPlayerTimer()
    {
        if (!m_player) return;
        if (auto it = m_videoSources.find(m_playerItem); it != m_videoSources.end() && it->second.grow)
        {
            PlayerSources const& s = it->second;
            SetProcessed(*s.grow, s.growFrom + s.growRate * (NowSeconds() - s.growStart));
        }
        if (m_player->ProcessedSeconds() != m_processedShown) UpdateTimeline();
        VideoPlayer::Pair const& pair = m_player->Current();
        if (!m_player->Playing() && !m_player->Busy() && !m_playPending && !pair.before.Empty() && pair.after.Empty() &&
            m_player->InProcessed(pair.before.pts))
        {
            m_player->Seek(m_player->PositionSeconds());
            StartPlayerTicks();
        }
    }

    // ---- test sources (until video items come from files) ------------------------------------------------------

    // SRUP_PLAYER_TEST opens a test video at start: "numbered" (frames with their number drawn in, 10 s at 25 fps, the
    // output twice the size), or "<folder>" or "<before folder>|<after folder>" (pictures read as frames at 25 fps).
    // SRUP_PLAYER_GROW = "<from>,<rate>" makes the output's processed part grow from <from> seconds at <rate> seconds
    // of video per second, as a running job would.
    void MainWindow::OpenPlayerTest()
    {
        wchar_t buffer[4096];
        DWORD n = GetEnvironmentVariableW(L"SRUP_PLAYER_TEST", buffer, DWORD(std::size(buffer)));
        if (n == 0 || n >= std::size(buffer)) return;
        std::wstring const spec(buffer, n);
        PlayerSources sources;
        std::wstring name, error;
        std::shared_ptr<TestSourceBase> after;
        if (spec == L"numbered")
        {
            sources.before = std::make_shared<NumberedSource>(640, 360, 250, 25, 1, false);
            after = std::make_shared<NumberedSource>(1280, 720, 250, 25, 1, true);
            name = L"numbered";
        }
        else if (DWORD const a = GetFileAttributesW(spec.substr(0, spec.find(L'|')).c_str()); a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY))
        {
            // Two video files through the video module: a source and an upscaled copy of it (an output as the job
            // writes it), the copy readable up to SRUP_PLAYER_GROW's moving end when that is set.
            size_t const bar = spec.find(L'|');
            name = spec.substr(0, bar);
            std::string e;
            sources.before = OpenModuleSource(name, {}, e);
            if (sources.before && bar != std::wstring::npos)
            {
                ModuleSourceOptions o;
                n = GetEnvironmentVariableW(L"SRUP_PLAYER_GROW", buffer, DWORD(std::size(buffer)));
                double from = 0, rate = 0;
                if (n > 0 && n < std::size(buffer) && swscanf_s(buffer, L"%lf,%lf", &from, &rate) == 2)
                {
                    double const start = NowSeconds(), end = sources.before->Info().StartSeconds() + sources.before->Info().DurationSeconds();
                    o.readableUntilSeconds = [from, rate, start, end](bool& growing) {
                        double const at = from + rate * (NowSeconds() - start);
                        growing = at < end;
                        return std::min(at, end);
                    };
                }
                sources.after = OpenModuleSource(spec.substr(bar + 1), o, e);
                if (!sources.after) sources.before = nullptr;
            }
            if (!sources.before)
            {
                ShowMessage(StrF(L"PlayerTestFailed", {std::wstring(e.begin(), e.end())}), InfoBarSeverity::Error);
                return;
            }
        }
        else
        {
            size_t const bar = spec.find(L'|');
            auto before = std::make_shared<ImageSequenceSource>();
            if (!before->Open(spec.substr(0, bar), 25, 1, error))
            {
                ShowMessage(StrF(L"PlayerTestFailed", {error}), InfoBarSeverity::Error);
                return;
            }
            sources.before = before;
            name = spec.substr(0, bar);
            if (bar != std::wstring::npos)
            {
                auto out = std::make_shared<ImageSequenceSource>();
                if (!out->Open(spec.substr(bar + 1), 25, 1, error))
                {
                    ShowMessage(StrF(L"PlayerTestFailed", {error}), InfoBarSeverity::Error);
                    return;
                }
                after = out;
            }
        }
        if (after) sources.after = after;
        n = GetEnvironmentVariableW(L"SRUP_PLAYER_GROW", buffer, DWORD(std::size(buffer)));
        double from = 0, rate = 0;
        if (after && n > 0 && n < std::size(buffer) && swscanf_s(buffer, L"%lf,%lf", &from, &rate) == 2)
        {
            sources.grow = after;
            sources.growFrom = from;
            sources.growRate = rate;
            sources.growStart = NowSeconds();
            SetProcessed(*after, from);
        }
        AddPlan plan;
        QueueItem item;
        item.kind = ItemKind::Video;
        item.path = name;
        plan.files.push_back(std::move(item));
        auto added = m_queue.Add(std::move(plan), PictureRun());
        if (added.empty()) return;
        m_videoSources[added.front()] = std::move(sources);
        RefreshQueueRows();
        ShowItem(added.front());
        UpdateQueueSummary();
        UpdateUpscaleUi();
    }
}
