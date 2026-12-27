#include "VideoPlayer.h"

#include <algorithm>
#include <climits>

namespace srup_app
{
    namespace
    {
        constexpr size_t kAhead = 8; // frames read ahead while playing (about a third of a second at 25 fps)
        constexpr double kAheadBytes = 256.0 * 1024 * 1024; // no more than this holds, but at least two
    }

    VideoPlayer::VideoPlayer(std::shared_ptr<FrameSource> before, std::shared_ptr<FrameSource> after)
        : m_before(std::move(before)), m_after(std::move(after))
    {
        m_info = m_before->Info();
        if (m_after) m_afterInfo = m_after->Info();
        double const pair = 4.0 * (double(m_info.width) * m_info.height + double(m_afterInfo.width) * m_afterInfo.height);
        m_aheadMost = size_t(std::clamp(kAheadBytes / std::max(1.0, pair), 2.0, double(kAhead)));
        m_cmds.push_back({CmdKind::Seek, m_info.startPts, 0});
        m_worker = std::thread([this] { WorkerMain(); });
    }

    VideoPlayer::~VideoPlayer()
    {
        {
            std::lock_guard lock(m_mutex);
            m_stop = true;
        }
        m_wake.notify_all();
        if (m_worker.joinable()) m_worker.join();
    }

    // ---- time ---------------------------------------------------------------------------------------------------------

    double VideoPlayer::FrameSeconds() const
    {
        if (m_info.frameRate > 0) return 1.0 / m_info.frameRate;
        if (m_info.frameCount > 0 && m_info.durationPts > 0) return m_info.DurationSeconds() / double(m_info.frameCount);
        return 1.0 / 25;
    }

    // Two timestamps of the two sources name the same frame when they differ by no more than the output's container
    // rounds: the writer keeps the source's timestamps, but the container may hold them in another time base. A quarter
    // of a frame at most, and not that alone: with a variable rate two frames can be closer than a quarter of the average.
    double VideoPlayer::Tolerance() const
    {
        double const unit = m_after ? 1.5 * m_afterInfo.timeBase.Seconds(1) : 0.0;
        return std::min(FrameSeconds() / 4, std::max(0.002, unit));
    }

    bool VideoPlayer::Matches(VideoFrame const& before, VideoFrame const& after) const
    {
        if (before.Empty() || after.Empty()) return false;
        return std::abs(m_info.timeBase.Seconds(before.pts) - m_afterInfo.timeBase.Seconds(after.pts)) <= Tolerance();
    }

    double VideoPlayer::DurationSeconds() const
    {
        if (m_info.durationPts > 0) return m_info.DurationSeconds();
        return double(m_info.frameCount) * FrameSeconds();
    }

    double VideoPlayer::PositionSeconds() const
    {
        if (m_current.before.Empty()) return m_asked;
        return m_info.timeBase.Seconds(m_current.before.pts) - m_info.StartSeconds();
    }

    bool VideoPlayer::InProcessed(int64_t pts) const
    {
        if (!m_after || pts == kNoPts) return false;
        int64_t const readable = m_after->ReadableUntil();
        if (readable == kNoPts) return false;
        if (readable == INT64_MAX) return true;
        return m_info.timeBase.Seconds(pts) <= m_afterInfo.timeBase.Seconds(readable) + Tolerance();
    }

    double VideoPlayer::ProcessedSeconds() const
    {
        if (!m_after) return 0;
        int64_t const readable = m_after->ReadableUntil();
        if (readable == kNoPts) return 0;
        double const duration = DurationSeconds();
        if (readable == INT64_MAX) return duration;
        double const end = m_afterInfo.timeBase.Seconds(readable) - m_info.StartSeconds() + FrameSeconds();
        return std::clamp(end, 0.0, duration);
    }

    // ---- commands (UI thread) -------------------------------------------------------------------------------------------

    void VideoPlayer::Seek(double seconds)
    {
        Pause();
        m_asked = std::max(0.0, seconds);
        // The frame on screen at that time: the last one starting at or before it (a microsecond of slack for rounding).
        int64_t const pts = m_info.timeBase.FromSeconds(m_info.StartSeconds() + m_asked + 1e-6);
        {
            std::lock_guard lock(m_mutex);
            // While the user drags along the timeline only the latest position matters.
            if (!m_cmds.empty() && m_cmds.back().kind == CmdKind::Seek) m_cmds.back().pts = pts;
            else m_cmds.push_back({CmdKind::Seek, pts, 0});
        }
        m_wake.notify_all();
    }

    void VideoPlayer::Step(int direction)
    {
        if (direction == 0) return;
        Pause();
        {
            std::lock_guard lock(m_mutex);
            if (!m_cmds.empty() && m_cmds.back().kind == CmdKind::Step) m_cmds.back().step += direction;
            else m_cmds.push_back({CmdKind::Step, 0, direction});
        }
        m_wake.notify_all();
    }

    bool VideoPlayer::Play(double now)
    {
        if (m_playing) return true;
        if (Busy() || m_current.before.Empty() || !m_current.processed || !InProcessed(m_current.before.pts)) return false;
        if (!m_info.variableFrameRate)
        {
            if (PositionSeconds() + 1.5 * FrameSeconds() > ProcessedSeconds()) return false; // the last frame
        }
        else if (int64_t const readable = m_after->ReadableUntil(); readable != INT64_MAX)
        {
            // The average length says nothing here. Twice the tolerance, as the time of the last frame made is up to 3 ms late
            // (ModuleVideo.cpp).
            if (m_info.timeBase.Seconds(m_current.before.pts) + 2 * Tolerance() >= m_afterInfo.timeBase.Seconds(readable)) return false;
        }
        {
            std::lock_guard lock(m_mutex);
            if (m_current.before.pts == m_lastPts) return false; // a file can be longer than its video
            m_playing = true;
            m_fill = true;
            ++m_playGen;
            m_ahead.clear();
            m_playEnd = false;
            m_shownPts = m_current.before.pts;
        }
        m_clockStart = PositionSeconds();
        m_wallStart = now;
        m_wake.notify_all();
        return true;
    }

    void VideoPlayer::Pause()
    {
        std::lock_guard lock(m_mutex);
        if (!m_playing && !m_fill) return;
        m_playing = false;
        m_fill = false;
        ++m_playGen;
        m_ahead.clear();
        m_playEnd = false;
    }

    bool VideoPlayer::Busy() const
    {
        std::lock_guard lock(m_mutex);
        return !m_cmds.empty() || m_working || m_haveResult;
    }

    bool VideoPlayer::Tick(double now)
    {
        bool changed = false;
        bool wake = false;
        {
            std::lock_guard lock(m_mutex);
            if (m_haveResult)
            {
                m_current = std::move(m_result);
                m_result = {};
                m_haveResult = false;
                ++m_serial;
                changed = true;
            }
            if (m_playing)
            {
                // Every frame that is due; when decoding falls behind, the late ones are passed over.
                while (!m_ahead.empty())
                {
                    double const due = m_wallStart + (m_info.timeBase.Seconds(m_ahead.front().before.pts) - m_info.StartSeconds() - m_clockStart);
                    if (due > now) break;
                    m_current = std::move(m_ahead.front());
                    m_ahead.pop_front();
                    ++m_serial;
                    changed = true;
                    wake = true;
                }
                m_shownPts = m_current.before.pts;
                if (m_ahead.empty() && m_playEnd)
                {
                    m_playing = false;
                    m_fill = false;
                    ++m_playGen;
                    m_playEnd = false;
                    changed = true;
                }
            }
        }
        if (wake) m_wake.notify_all();
        return changed;
    }

    // ---- worker -----------------------------------------------------------------------------------------------------------

    VideoFrame VideoPlayer::PairAfter(VideoFrame const& before)
    {
        if (!m_after || before.Empty() || !InProcessed(before.pts)) return {};
        auto checked = [this, &before](VideoFrame const& a) -> VideoFrame {
            // Never a frame beyond the committed part, whatever a source does.
            int64_t const readable = m_after->ReadableUntil();
            if (readable == kNoPts || (readable != INT64_MAX && a.pts > readable)) return {};
            return Matches(before, a) ? a : VideoFrame{};
        };
        if (Matches(before, m_afterLast)) return checked(m_afterLast);
        double const want = m_info.timeBase.Seconds(before.pts);
        double const tol = Tolerance();
        // Close behind the wanted frame: read on (playback and steps forward); anything else: seek.
        if (!m_afterLast.Empty())
        {
            double const last = m_afterInfo.timeBase.Seconds(m_afterLast.pts);
            if (last < want && want - last < 1.0)
            {
                for (;;)
                {
                    VideoFrame a;
                    ReadResult r = m_after->Next(a);
                    if (r == ReadResult::NotYet) r = m_after->Next(a); // where the file ended when opened: it has grown since
                    if (r != ReadResult::Ok) return {};
                    m_afterLast = a;
                    double const t = m_afterInfo.timeBase.Seconds(a.pts);
                    if (std::abs(t - want) <= tol) return checked(a);
                    if (t > want + tol) return {}; // the output has no frame at this time
                }
            }
        }
        VideoFrame a;
        if (m_after->Seek(m_afterInfo.timeBase.FromSeconds(want + tol), a) != ReadResult::Ok) return {};
        m_afterLast = a;
        return checked(a);
    }

    void VideoPlayer::Publish(VideoFrame before)
    {
        Pair p;
        p.processed = InProcessed(before.pts);
        p.after = PairAfter(before);
        p.before = std::move(before);
        std::lock_guard lock(m_mutex);
        m_shownPts = p.before.pts;
        m_result = std::move(p);
        m_haveResult = true;
    }

    bool VideoPlayer::Superseded() const
    {
        std::lock_guard lock(m_mutex);
        return m_stop || std::any_of(m_cmds.begin(), m_cmds.end(), [](Cmd const& c) { return c.kind == CmdKind::Seek; });
    }

    void VideoPlayer::Execute(Cmd const& cmd)
    {
        VideoFrame b;
        if (cmd.kind == CmdKind::Seek)
        {
            if (m_before->Seek(cmd.pts, b) != ReadResult::Ok) return;
            m_readerLast = b.pts;
            Publish(std::move(b));
            return;
        }
        int64_t shown;
        {
            std::lock_guard lock(m_mutex);
            shown = m_shownPts;
        }
        if (shown == kNoPts) return;
        if (cmd.step > 0)
        {
            // The reader may have read ahead for playback: back to the frame shown first.
            if (m_readerLast != shown)
            {
                VideoFrame s;
                if (m_before->Seek(shown, s) != ReadResult::Ok) return;
                m_readerLast = s.pts;
            }
            for (int i = 0; i < cmd.step; ++i)
            {
                VideoFrame n;
                ReadResult const r = m_before->Next(n);
                if (r != ReadResult::Ok) break; // the last frame: stay
                m_readerLast = n.pts;
                b = std::move(n);
            }
        }
        else
        {
            int64_t target = shown;
            int back = -cmd.step;
            double const unit = m_info.timeBase.Seconds(1);
            // Several at once (the key held down): each step decodes from the keyframe before it, so with frames of even
            // length one seek goes all the way, to the middle of the frame that many back.
            if (back > 1 && !m_info.variableFrameRate && unit > 0)
            {
                target = std::max(m_info.startPts + 1, shown - int64_t(std::llround((back - 0.5) * FrameSeconds() / unit)) + 1);
                back = 1;
            }
            for (int i = 0; i < back && !Superseded(); ++i)
            {
                VideoFrame p;
                if (m_before->Seek(target - 1, p) != ReadResult::Ok) break;
                m_readerLast = p.pts;
                bool const moved = p.pts < target;
                target = p.pts;
                b = std::move(p);
                if (!moved) break; // the first frame
            }
        }
        if (!b.Empty()) Publish(std::move(b));
    }

    void VideoPlayer::WorkerMain()
    {
        uint64_t positionedGen = 0;
        std::unique_lock lock(m_mutex);
        for (;;)
        {
            m_wake.wait_for(lock, std::chrono::milliseconds(50), [this] {
                return m_stop || !m_cmds.empty() || (m_fill && !m_playEnd && m_ahead.size() < m_aheadMost);
            });
            if (m_stop) return;
            if (!m_cmds.empty())
            {
                Cmd const cmd = m_cmds.front();
                m_cmds.pop_front();
                m_working = true;
                lock.unlock();
                try
                {
                    Execute(cmd);
                }
                catch (std::exception const&) // no memory for a frame: the one shown stays
                {
                    m_readerLast = kNoPts; // the readers may have moved
                    m_afterLast = {};
                }
                lock.lock();
                m_working = false;
                continue;
            }
            if (!(m_fill && !m_playEnd && m_ahead.size() < m_aheadMost)) continue;
            uint64_t const gen = m_playGen;
            int64_t const from = m_shownPts;
            lock.unlock();
            Pair p;
            bool end = false, last = false;
            try
            {
                if (positionedGen != gen)
                {
                    // A new play session starts after the frame shown.
                    if (m_readerLast != from)
                    {
                        VideoFrame s;
                        if (m_before->Seek(from, s) == ReadResult::Ok) m_readerLast = s.pts;
                    }
                    positionedGen = gen;
                }
                VideoFrame b;
                ReadResult const r = m_before->Next(b);
                last = r == ReadResult::EndOfStream;
                if (r != ReadResult::Ok) end = true;
                else
                {
                    m_readerLast = b.pts;
                    if (!InProcessed(b.pts)) end = true; // the processed range ends here: playback stops at the frame before
                    else
                    {
                        p.processed = true;
                        p.after = PairAfter(b);
                        p.before = std::move(b);
                    }
                }
            }
            catch (std::exception const&) // no memory for a frame: playback stops here
            {
                m_readerLast = kNoPts;
                m_afterLast = {};
                end = true;
            }
            lock.lock();
            if (gen != m_playGen) continue; // paused or restarted meanwhile
            if (last) m_lastPts = m_readerLast;
            if (end) m_playEnd = true;
            else m_ahead.push_back(std::move(p));
        }
    }
}
