// Tests of a run that this PC and a rented GPU share (src/app/SplitRun.cpp), and of the order of work on this PC (src/app/RunPipeline.cpp).
#include <algorithm>
#include <cmath>
#include <set>
#include <vector>

#include "RunPipeline.h"
#include "SplitRun.h"
#include "test.h"

using namespace srup_app;

namespace {

bool Near(double a, double b) { return std::fabs(a - b) < 1e-6; }

using Action = RunPipeline::Action;

std::vector<uint64_t> Of(std::vector<RunPipeline::Step> const& steps, Action action)
{
    std::vector<uint64_t> ids;
    for (auto const& s : steps)
        if (s.action == action) ids.push_back(s.id);
    return ids;
}

bool Finishes(std::vector<RunPipeline::Step> const& steps) { return !Of(steps, Action::Finish).empty(); }

// Decodes, upscales and writes whatever the pipeline asks for, until it asks for nothing more. The files in the order they were run.
std::vector<uint64_t> RunAll(RunPipeline& p, size_t slots, bool& finished)
{
    std::vector<uint64_t> ran;
    finished = false;
    for (;;)
    {
        auto const steps = p.Pump(slots);
        if (steps.empty()) return ran;
        for (auto const& s : steps)
        {
            if (s.action == Action::Prepare) p.Prepared(s.id, true);
            if (s.action == Action::Run)
            {
                ran.push_back(s.id);
                p.RunEnded(s.id, true, true);
                p.Written(s.id);
            }
            if (s.action == Action::Finish) finished = true;
        }
    }
}

}  // namespace

// ---- the order of work on this PC ----------------------------------------------------------------------------------

TEST(pipeline_runs_a_fixed_list_in_order_and_finishes_once)
{
    RunPipeline p;
    p.Start({1, 2, 3});
    CHECK(!p.Wants(1)); // it has files of its own to take first
    bool finished = false;
    CHECK((RunAll(p, 2, finished) == std::vector<uint64_t>{1, 2, 3}));
    CHECK(finished && !p.Active());
    CHECK(p.Pump(2).empty());
    CHECK(!p.Wants(2));
}

TEST(pipeline_held_open_waits_for_more_files)
{
    RunPipeline p;
    p.Start({});
    p.HoldOpen(true);
    CHECK(p.Pump(2).empty() && p.Active()); // not even one file: it does not finish
    CHECK(p.Wants(2));
    CHECK(p.Append(7) && !p.Wants(2)); // that one is to be taken first
    CHECK((Of(p.Pump(2), Action::Prepare) == std::vector<uint64_t>{7}));
    CHECK(p.Wants(2) && !p.Wants(1)); // room for one more beside it
    CHECK(p.Append(8));
    bool finished = false;
    CHECK((Of(p.Pump(2), Action::Prepare) == std::vector<uint64_t>{8}));
    p.Prepared(7, true);
    p.Prepared(8, true);
    CHECK((RunAll(p, 2, finished) == std::vector<uint64_t>{7, 8}));
    CHECK(!finished && p.Active());
    p.HoldOpen(false);
    CHECK(Finishes(p.Pump(2)));
    CHECK(!p.Append(9)); // over
}

TEST(pipeline_closed_while_a_file_is_under_way_finishes_after_it)
{
    RunPipeline p;
    p.Start({1});
    p.HoldOpen(true);
    (void)p.Pump(1);
    p.Prepared(1, true);
    CHECK((Of(p.Pump(1), Action::Run) == std::vector<uint64_t>{1}));
    p.HoldOpen(false);
    CHECK(p.Pump(1).empty());
    p.RunEnded(1, true, true);
    CHECK(p.Pump(1).empty()); // still being written
    p.Written(1);
    CHECK(Finishes(p.Pump(1)));
}

TEST(pipeline_takes_a_file_again_only_when_it_is_over)
{
    RunPipeline p;
    p.Start({1, 2, 3});
    p.HoldOpen(true);
    CHECK(!p.Append(1)); // waits already
    CHECK(!p.Append(0));
    CHECK((Of(p.Pump(2), Action::Prepare) == std::vector<uint64_t>{1, 2}));
    CHECK(!p.Append(1)); // being read
    p.Prepared(1, false); // it could not be read
    p.Removed(2);         // and this one was taken by the rented GPU meanwhile
    CHECK(p.Append(1));
    CHECK(p.Append(2));
    bool finished = false;
    CHECK((RunAll(p, 2, finished) == std::vector<uint64_t>{3, 1, 2})); // each once
    CHECK(!finished);
    CHECK(p.InFlightCount() == 0);
    CHECK(p.Append(1)); // done, and wanted anew
    p.HoldOpen(false);
    CHECK((RunAll(p, 1, finished) == std::vector<uint64_t>{1}));
    CHECK(finished);
}

// ---- how fast the rented GPU is ------------------------------------------------------------------------------------

TEST(split_pace_goes_by_the_estimate_until_it_is_measured)
{
    SplitPace pace;
    pace.Begin(400, 100, 2); // 200 s until it works, then 2 s for each tile
    CHECK(!pace.Working());
    CHECK(Near(pace.PerWork(), 2));
    CHECK(Near(pace.Left(100, 0), 400));
    CHECK(Near(pace.Left(100, 50), 350));
    CHECK(Near(pace.Left(100, 1000), 260)); // late: it will not begin this second either
    CHECK(Near(pace.Left(-1, 0), 200));

    pace.Progress(1, 1, 300); // the first tile: its time is not known
    CHECK(pace.Working());
    CHECK(Near(pace.PerWork(), 2) && Near(pace.Left(99, 300), 198));
    pace.Progress(1, 2, 301);
    CHECK(Near(pace.PerWork(), 2)); // too little to go by
    pace.Progress(1, 5, 302);
    CHECK(Near(pace.PerWork(), 0.5) && Near(pace.Left(95, 302), 47.5));
}

TEST(split_pace_counts_each_tile_once)
{
    SplitPace pace;
    pace.Begin(100, 10, 5);
    pace.Progress(1, 4, 10);
    pace.Progress(1, 8, 14); // 4 in 4 s
    CHECK(Near(pace.PerWork(), 1));
    pace.Progress(1, 8, 50); // nothing new, as when its result is fetched: no time passes for it either
    pace.Progress(1, 2, 60); // the machine has lost it and begins anew
    CHECK(Near(pace.PerWork(), 1));
    pace.Progress(2, 4, 12); // told late
    CHECK(Near(pace.PerWork(), 0.5));
    pace.Begin(100, 10, 5); // another run
    CHECK(!pace.Working() && Near(pace.PerWork(), 5));
}

TEST(split_pace_takes_an_estimate_that_does_not_add_up)
{
    SplitPace pace;
    pace.Begin(10, 100, 2);
    CHECK(Near(pace.Left(0, 0), 60) && Near(pace.Left(100, 0), 260));
    pace.Begin(0, 0, -1);
    CHECK(Near(pace.PerWork(), 0));
}

// ---- which picture this PC takes -----------------------------------------------------------------------------------

TEST(split_takes_from_the_back)
{
    std::vector<SplitPicture> const waiting{{1, 10}, {2, 10}, {3, 10}};
    CHECK(SplitTake(waiting, {true, 0, 500, 3}) == 3);
    CHECK(SplitTake(waiting, {false, 10, 500, 3}) == 3);
    CHECK(SplitTake({}, {true, 0, 500, 1}) == 0);
}

TEST(split_leaves_what_the_rented_gpu_has_done_sooner)
{
    std::vector<SplitPicture> const waiting{{1, 10}, {2, 10}, {3, 100}};
    CHECK(SplitTake(waiting, {true, 0, 101, 5}) == 3);
    CHECK(SplitTake(waiting, {true, 0, 100, 5}) == 2);  // the last one is too much for this PC, the one before it is not
    CHECK(SplitTake(waiting, {false, 90, 100, 5}) == 0); // it has enough to do
    CHECK(SplitTake(waiting, {true, 0, 9, 5}) == 0);
}

TEST(split_takes_one_at_a_time_while_the_speed_here_is_not_known)
{
    std::vector<SplitPicture> const waiting{{1, 0}, {2, 0}};
    CHECK(SplitTake(waiting, {true, 0, 500, 2}) == 2);
    CHECK(SplitTake(waiting, {false, -1, 500, 2}) == 0);
    CHECK(SplitTake({{1, 0}}, {true, 0, 500, 1}) == 0); // the only one is the rented GPU's: it is paid for
    CHECK(SplitTake({{1, 0}}, {true, 0, 500, 2}) == 1); // it has another under way
    CHECK(SplitTake({{1, 0}}, {true, 0, 500, 1, true}) == 1); // this PC has done one while the rented GPU was starting: it need not wait for it
    CHECK(SplitTake({{1, 0}}, {false, -1, 500, 1, true}) == 0); // but one at a time
    CHECK(SplitTake({{1, 10}, {2, 0}}, {false, 10, 500, 2}) == 1); // known at one scale and not at the other
    CHECK(SplitTake({{1, 10}}, {true, 0, 500, 1}) == 1); // known, and sooner done here: the rental ends without having begun
}

// The whole of a run, second by second: every picture is made once, and neither side is idle for longer than one picture takes.
TEST(split_shares_a_batch_and_both_end_together)
{
    struct Case
    {
        double here, there, starts; // seconds for a picture, and until the rented GPU works
        size_t pictures;
    };
    for (Case const c : {Case{10, 2, 100, 200}, Case{2, 10, 100, 200}, Case{30, 1, 60, 50}, Case{5, 5, 300, 40}, Case{5, 5, 300, 3}})
    {
        std::vector<uint64_t> there;
        for (uint64_t id = 1; id <= c.pictures; ++id) there.push_back(id);
        std::set<uint64_t> made;
        SplitPace pace;
        pace.Begin(c.starts + double(c.pictures) * 4, double(c.pictures) * 4, 1); // four tiles each; the estimate knows nothing of `there`
        double hereUntil = 0, thereUntil = 0, hereEnd = 0, thereEnd = 0;
        uint64_t hereHas = 0, thereHas = 0;
        for (double now = 0; now < 5000; now += 0.5)
        {
            if (hereHas && now >= hereUntil)
            {
                CHECK(made.insert(hereHas).second);
                hereHas = 0, hereEnd = now;
            }
            if (thereHas && now >= thereUntil)
            {
                CHECK(made.insert(thereHas).second);
                pace.Progress(thereHas, 4, now);
                thereHas = 0, thereEnd = now;
            }
            if (!thereHas && !there.empty() && now >= c.starts)
            {
                thereHas = there.front(), thereUntil = now + c.there;
                there.erase(there.begin());
            }
            if (hereHas) continue;
            std::vector<SplitPicture> waiting;
            for (uint64_t id : there) waiting.push_back({id, c.here});
            size_t const has = there.size() + (thereHas ? 1 : 0);
            if (uint64_t const id = SplitTake(waiting, {true, 0, pace.Left(double(has) * 4, now), has}))
            {
                hereHas = id, hereUntil = now + c.here;
                CHECK(there.back() == id); // all are of one size
                there.pop_back();
            }
        }
        CHECK(made.size() == c.pictures);
        double const longest = std::max(c.here, c.there) + 1;
        if (thereEnd > 0 && hereEnd > 0) CHECK(std::fabs(thereEnd - hereEnd) <= 2 * longest);
        // Sooner than either of the two alone, or as soon.
        double const end = std::max(hereEnd, thereEnd), alone = std::min(c.here * double(c.pictures), c.starts + c.there * double(c.pictures));
        CHECK(end <= alone + longest);
    }
}

TEST(split_retries_what_failed_on_the_rented_gpu)
{
    CHECK(SplitRetries(RunError::PictureOutOfMemory) && SplitRetries(RunError::PictureTooLarge) && SplitRetries(RunError::PictureEndsWorker));
    CHECK(!SplitRetries(RunError::NoMemoryHere)); // computed and paid for: this PC had no memory to take it
    CHECK(!SplitRetries(RunError::None));
}
