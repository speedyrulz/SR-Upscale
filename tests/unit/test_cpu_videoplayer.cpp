// Tests of the viewer's video player without the drawing (src/app/VideoPlayer.cpp), on sources that hold no pictures.
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <new>
#include <thread>
#include <vector>

#include "VideoPlayer.h"
#include "test.h"

using namespace srup_app;

namespace {

// The frames of a video by their timestamps, and what was asked of it.
struct ListSource final : FrameSource
{
    FrameSourceInfo info;
    std::vector<int64_t> pts;
    std::atomic<int64_t> readable{INT64_MAX};
    std::atomic<int> seeks{0}, nexts{0};
    std::atomic<bool> hold{false};     // the reads wait
    std::atomic<bool> noMemory{false}; // the reads fail as a frame buffer that cannot be allocated does
    int64_t limit = INT64_MAX;         // as sv::Reader: up to here when it was opened, further from the next call on
    bool atLimit = false;
    size_t next = 0;

    FrameSourceInfo const& Info() const override { return info; }
    int64_t ReadableUntil() const override { return readable; }
    ReadResult Next(VideoFrame& out) override
    {
        ++nexts;
        return Read(out);
    }
    ReadResult Seek(int64_t at, VideoFrame& out) override
    {
        ++seeks;
        for (next = 0; next + 1 < pts.size() && pts[next + 1] <= at;) ++next;
        return Read(out);
    }
    ReadResult Read(VideoFrame& out)
    {
        while (hold) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (noMemory) throw std::bad_alloc();
        if (next >= pts.size()) return ReadResult::EndOfStream;
        if (atLimit) limit = readable;
        atLimit = pts[next] > limit;
        if (atLimit) return ReadResult::NotYet;
        out.pts = pts[next++];
        out.image = std::make_shared<HostImage>();
        return ReadResult::Ok;
    }
};

// `frames` frames at 25 per second.
std::shared_ptr<ListSource> Steady(int64_t frames, int32_t width = 640, int32_t height = 360)
{
    auto s = std::make_shared<ListSource>();
    for (int64_t i = 0; i < frames; ++i) s->pts.push_back(i);
    s->info.width = width;
    s->info.height = height;
    s->info.frameRate = 25;
    s->info.durationPts = s->info.frameCount = frames;
    return s;
}

template <class F> bool Within10s(F const& done)
{
    for (auto const end = std::chrono::steady_clock::now() + std::chrono::seconds(10); !done();)
    {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

// Until what was asked for is shown.
void Settle(VideoPlayer& p)
{
    CHECK(Within10s([&] {
        p.Tick(0);
        return !p.Busy() && !p.Current().before.Empty();
    }));
}

// Plays from the frame shown, the clock going on by a frame with each one: the number of frames shown.
int PlayOn(VideoPlayer& p, std::function<void(VideoPlayer::Pair const&)> const& shown = {})
{
    if (!p.Play(0)) return 0;
    int n = 0;
    CHECK(Within10s([&] {
        uint64_t const was = p.Serial();
        p.Tick((n + 1) * 0.04 + 0.001);
        if (p.Serial() != was)
        {
            ++n;
            if (shown) shown(p.Current());
        }
        return !p.Playing();
    }));
    return n;
}

}  // namespace

// Left held down: the repeats that come while the picture for the first is still being decoded are one jump.
TEST(player_steps_back_held_down_are_one_seek)
{
    auto video = Steady(100);
    VideoPlayer p(video, nullptr);
    p.Seek(2);
    Settle(p);
    int const before = video->seeks;
    video->hold = true;
    p.Step(-1);
    CHECK(Within10s([&] { return video->seeks > before; }));
    for (int i = 0; i < 29; ++i) p.Step(-1);
    video->hold = false;
    Settle(p);
    CHECK(p.Current().before.pts == 20);
    CHECK(video->seeks == before + 2);
    // More steps than there are frames: the first one.
    for (int i = 0; i < 40; ++i) p.Step(-1);
    Settle(p);
    CHECK(p.Current().before.pts == 0);
}

// Frames of uneven length are stepped back one at a time, until something else is asked for.
TEST(player_steps_back_end_when_the_user_goes_elsewhere)
{
    auto video = Steady(100);
    video->info.variableFrameRate = true;
    VideoPlayer p(video, nullptr);
    p.Seek(2);
    Settle(p);
    int const before = video->seeks;
    video->hold = true;
    p.Step(-1);
    CHECK(Within10s([&] { return video->seeks > before; }));
    for (int i = 0; i < 29; ++i) p.Step(-1);
    p.Seek(3);
    video->hold = false;
    Settle(p);
    CHECK(p.Current().before.pts == 75);
    CHECK(video->seeks == before + 2);
}

TEST(player_play_at_the_end_says_there_is_nothing_to_play)
{
    auto after = Steady(10);
    after->readable = 4;
    VideoPlayer p(Steady(10), after);
    Settle(p);
    CHECK(PlayOn(p) == 4);
    CHECK(p.Current().before.pts == 4);
    CHECK(!p.Play(0)); // the window then goes back to the start (MainWindow::TogglePlay)
    after->readable = 9; // the job has made more
    CHECK(PlayOn(p) == 5);
    CHECK(!p.Play(0));
    p.Seek(0);
    Settle(p);
    CHECK(PlayOn(p) == 9);

    // Sound longer than the picture: the file's length is not the last frame's end.
    auto longer = Steady(10);
    longer->info.durationPts = 20;
    VideoPlayer q(longer, Steady(10));
    Settle(q);
    CHECK(PlayOn(q) == 9);
    CHECK(!q.Play(0));
}

// Slides held for long, then short ones: how long a frame is on average says nothing of what follows the one shown.
TEST(player_plays_the_last_frames_of_a_variable_rate)
{
    auto slides = [] {
        auto s = std::make_shared<ListSource>();
        s->pts = {0, 30000, 60000, 61000, 62000, 63000, 64000};
        s->info.timeBase = {1, 1000};
        s->info.frameRate = 7 / 65.0;
        s->info.variableFrameRate = true;
        s->info.durationPts = 65000;
        s->info.frameCount = 7;
        return s;
    };
    auto after = slides();
    VideoPlayer p(slides(), after);
    p.Seek(62);
    Settle(p);
    CHECK(p.Play(0));
    CHECK(Within10s([&] {
        p.Tick(1e9);
        return !p.Playing();
    }));
    CHECK(p.Current().before.pts == 64000);
    CHECK(!p.Play(0));

    // The output of a job that was stopped: its last frame's time as the app gives it, up to 3 ms more.
    after->readable = 62003;
    p.Seek(61);
    Settle(p);
    CHECK(p.Play(0));
    p.Seek(62);
    Settle(p);
    CHECK(!p.Play(0));
}

// Still for long, then 60 frames a second: far less than a quarter of the average frame lies between two frames.
TEST(player_pairs_the_frames_of_a_variable_rate)
{
    auto screen = [] {
        auto s = std::make_shared<ListSource>();
        for (int64_t t = 0; t < 10000; t += 1000)
            for (int64_t i = 0; i < 10; ++i) s->pts.push_back(t + (i * 50 + 1) / 3);
        s->info.timeBase = {1, 1000};
        s->info.frameRate = 10;
        s->info.variableFrameRate = true;
        s->info.durationPts = 10000;
        s->info.frameCount = 100;
        return s;
    };
    VideoPlayer p(screen(), screen());
    Settle(p);
    int wrong = 0;
    auto check = [&](VideoPlayer::Pair const& pair) { wrong += pair.after.Empty() || pair.after.pts != pair.before.pts; };
    for (int i = 0; i < 30; ++i)
    {
        check(p.Current());
        p.Step(1);
        Settle(p);
    }
    CHECK(wrong == 0);
    for (double t = 5.001; t < 5.16; t += 0.01)
    {
        p.Seek(t);
        Settle(p);
        check(p.Current());
    }
    CHECK(wrong == 0);
}

// The output grows while it is played: its reader stops once where the file ended before, and reads on when asked again.
TEST(player_goes_on_where_the_output_ended_before)
{
    auto after = Steady(20);
    after->readable = after->limit = 9;
    VideoPlayer p(Steady(20), after);
    Settle(p);
    int without = 0;
    CHECK(PlayOn(p, [&](VideoPlayer::Pair const& pair) {
              if (pair.before.pts == 1) after->readable = 19;
              without += pair.after.Empty();
          }) == 19);
    CHECK(without == 0);
}

TEST(player_reads_ahead_less_for_large_frames)
{
    auto ahead = [](int32_t width, int32_t height, int most) {
        auto video = Steady(100, 1920, 1080);
        VideoPlayer p(video, Steady(100, width, height));
        Settle(p);
        CHECK(p.Play(1e9)); // no frame is due
        CHECK(Within10s([&] { return video->nexts >= most; }));
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        return int(video->nexts);
    };
    CHECK(ahead(1920, 1080, 8) == 8);
    CHECK(ahead(7680, 4320, 2) == 2);
}

TEST(player_survives_a_frame_without_memory)
{
    auto video = Steady(100);
    VideoPlayer p(video, Steady(100));
    Settle(p);
    video->noMemory = true;
    p.Seek(2);
    Settle(p);
    CHECK(p.Current().before.pts == 0); // the frame shown stays
    CHECK(PlayOn(p) == 0);
    video->noMemory = false;
    CHECK(PlayOn(p) == 99); // there is again: it goes on from there
}

// The output's reader has gone to another place when the memory for its frame is missing.
TEST(player_finds_the_result_again_after_a_frame_without_memory)
{
    auto after = Steady(2000);
    VideoPlayer p(Steady(2000), after);
    p.Seek(10);
    Settle(p);
    after->noMemory = true;
    p.Seek(60);
    Settle(p);
    CHECK(p.Current().before.pts == 250);
    after->noMemory = false;
    p.Seek(10.1);
    Settle(p);
    CHECK(p.Current().before.pts == 252);
    CHECK(p.Current().after.pts == 252);
}

// The window opens the player again at the position of the one before, twice in a row when a job is cancelled.
TEST(player_position_is_the_one_asked_for_until_a_frame_is_there)
{
    auto video = Steady(100);
    video->hold = true;
    VideoPlayer p(video, nullptr);
    CHECK(p.PositionSeconds() == 0);
    p.Seek(2);
    CHECK(p.PositionSeconds() == 2);
    video->hold = false;
    Settle(p);
    CHECK(std::fabs(p.PositionSeconds() - 2) < 1e-9);
}
