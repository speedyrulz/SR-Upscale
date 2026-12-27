// The viewer's video player without the drawing (video plan, work package A2): two frame sources in step, "before"
// (the source video) and "after" (the output, possibly still being written), paired by timestamp; play, pause, seek
// and single-frame steps; the processed range, which may grow while a job runs. Plain C++ so it is tested on its own.
//
// Rules:
// - An "after" frame is shown only with the "before" frame of the same timestamp, and only inside the processed range
//   (up to the after source's ReadableUntil). Nothing beyond it is ever read from the after source.
// - Play plays the processed range: it starts only from a frame inside it and stops at its end (or the video's end).
// - Outside the processed range the player works on stills: seek and step give the source frame with no "after" frame;
//   the window makes the "after" side of such a still on demand (MainWindow.Player.cpp).
//
// Decoding runs on the player's own worker thread; every public call is made from one thread (the UI thread).
#pragma once

#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

#include "FrameSource.h"

namespace srup_app
{
    class VideoPlayer
    {
    public:
        struct Pair
        {
            VideoFrame before;
            VideoFrame after;      // empty outside the processed range (or when the after source has no such frame)
            bool processed = false; // the frame lies inside the processed range
        };

        // `after` may be null: nothing is processed yet. Shows the first frame once it is decoded.
        VideoPlayer(std::shared_ptr<FrameSource> before, std::shared_ptr<FrameSource> after);
        ~VideoPlayer();
        VideoPlayer(VideoPlayer const&) = delete;
        VideoPlayer& operator=(VideoPlayer const&) = delete;

        FrameSourceInfo const& Info() const { return m_info; }
        FrameSourceInfo const* AfterInfo() const { return m_after ? &m_afterInfo : nullptr; }

        // Moves to the frame shown at `seconds` from the first frame. Pauses playback.
        void Seek(double seconds);
        // One frame forward (+1) or back (-1), exactly. Pauses playback.
        void Step(int direction);
        // Starts playing from the frame shown, `now` being a steady clock in seconds. False when the frame shown is not
        // inside the processed range or is its last frame: there is nothing to play.
        bool Play(double now);
        void Pause();
        bool Playing() const { return m_playing; }

        // Once per drawn frame while playing (and after any command): brings the frame shown up to `now`. True when
        // the frame shown changed or playback stopped by itself (the window then redraws and updates its controls).
        bool Tick(double now);
        // The pair shown, and a number that changes whenever it does.
        Pair const& Current() const { return m_current; }
        uint64_t Serial() const { return m_serial; }
        // A seek or step is being worked on.
        bool Busy() const;

        double DurationSeconds() const;
        double PositionSeconds() const; // the shown frame's start, from the first frame (before one is shown: as asked for)
        // The end of the processed range in seconds from the first frame (the end of its last frame): 0 = nothing.
        double ProcessedSeconds() const;
        bool Growing() const { return m_after && m_after->Growing(); }
        // Whether the before frame at `pts` lies inside the processed range now.
        bool InProcessed(int64_t pts) const;
        double FrameSeconds() const; // one frame's length (the average for a variable rate)

    private:
        enum class CmdKind { Seek, Step };
        struct Cmd
        {
            CmdKind kind = CmdKind::Seek;
            int64_t pts = 0;
            int step = 0;
        };

        void WorkerMain();
        void Execute(Cmd const& cmd);
        bool Superseded() const; // the player closes, or a seek waits: the command in hand no longer matters
        // Reads the after frame of `before` (after source, worker thread).
        VideoFrame PairAfter(VideoFrame const& before);
        bool Matches(VideoFrame const& before, VideoFrame const& after) const;
        double Tolerance() const;
        void Publish(VideoFrame before); // a seek or step result, worker thread

        std::shared_ptr<FrameSource> m_before, m_after;
        FrameSourceInfo m_info, m_afterInfo;
        size_t m_aheadMost = 0; // pairs read ahead while playing

        // Worker thread only.
        int64_t m_readerLast = kNoPts; // the last before frame the reader handed out
        VideoFrame m_afterLast;        // the last after frame read

        mutable std::mutex m_mutex;
        std::condition_variable m_wake;
        bool m_stop = false;
        std::deque<Cmd> m_cmds;
        bool m_working = false;      // a command is being executed
        bool m_haveResult = false;
        Pair m_result;               // the last seek or step result, for the UI thread
        int64_t m_shownPts = kNoPts; // the frame the UI shows, for the worker (steps and play start from it)
        uint64_t m_playGen = 0;      // a new play session
        bool m_fill = false;         // the worker reads ahead for playback
        std::deque<Pair> m_ahead;    // read ahead, in order
        bool m_playEnd = false;      // the next frame is beyond the processed range or the video's end
        int64_t m_lastPts = kNoPts;  // the video's last frame, once playback has come to it

        // UI thread only.
        Pair m_current;
        double m_asked = 0;          // the last Seek's
        uint64_t m_serial = 0;
        bool m_playing = false;
        double m_clockStart = 0;     // seconds of the frame shown when play started
        double m_wallStart = 0;

        std::thread m_worker; // last
    };
}
