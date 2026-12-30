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
    CHECK(Near(pace.Left(100, 100, 0), 400));
    CHECK(Near(pace.Left(100, 100, 50), 350));
    CHECK(Near(pace.Left(100, 100, 1000), 260)); // late: it will not begin this second either
    CHECK(Near(pace.Left(-1, -1, 0), 200));

    pace.Progress(1, 1, 300); // the first tile: its time is not known
    CHECK(pace.Working());
    CHECK(Near(pace.PerWork(), 2) && Near(pace.Left(99, 99, 300), 198));
    pace.Progress(1, 2, 301);
    CHECK(Near(pace.PerWork(), 2)); // too little to go by
    pace.Progress(1, 5, 302);
    CHECK(Near(pace.PerWork(), 0.5) && Near(pace.Left(95, 95, 302), 47.5));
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
    CHECK(Near(pace.Left(0, 0, 0), 60) && Near(pace.Left(100, 100, 0), 260));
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

TEST(split_pace_counts_the_way_of_the_results)
{
    SplitPace pace;
    pace.Begin(10, 100, 2);
    pace.Progress(1, 1, 100);
    pace.Progress(1, 11, 110); // 1 s for each tile
    CHECK(!pace.Arriving());
    CHECK(Near(pace.Left(10, 40, 110), 10)); // how long they take to come is not known
    pace.Arrived(1, 1, 110, true);
    pace.Arrived(1, 2, 113, true);
    CHECK(!pace.Arriving()); // too little to go by
    pace.Arrived(1, 5, 122, true); // 3 s for each
    CHECK(pace.Arriving());
    CHECK(Near(pace.Left(10, 40, 122), 120)); // the line is what takes the time
    CHECK(Near(pace.Left(10, 3, 122), 10));   // or the rented GPU
    CHECK(Near(pace.Left(0, -1, 122), 0));
    pace.Begin(10, 100, 2); // another run
    CHECK(!pace.Arriving());
}

TEST(split_pace_leaves_out_that_no_result_was_there_to_come)
{
    SplitPace pace;
    pace.Begin(10, 100, 2);
    pace.Progress(1, 1, 5);
    for (int picture = 0; picture < 4; ++picture) // made in 14 s, and here 1 s after that, in four parts
        for (int part = 1; part <= 4; ++part) pace.Arrived(uint64_t(picture + 1), part, picture * 15 + 14 + part * 0.25, part < 4);
    CHECK(pace.Arriving() && Near(pace.Left(0, 8, 60), 2)); // not 30
}

TEST(split_pace_leaves_out_what_this_pc_did_not_do_for_the_batch)
{
    SplitPace pace;
    pace.Begin(10, 100, 2);
    for (int tile = 0; tile <= 4; ++tile) pace.Here(1, tile, 10 + tile);
    pace.HereIdle(); // it had none left; or did one of its own, which is not counted in tiles
    pace.Here(2, 1, 500);
    pace.Here(2, 3, 502);
    CHECK(Near(pace.PerWorkHere(9), 1));
}

TEST(split_pace_measures_this_pc_with_the_time_between_two_pictures)
{
    SplitPace pace;
    pace.Begin(10, 100, 2);
    CHECK(Near(pace.PerWorkHere(1.5), 1.5));
    for (int picture = 0; picture < 4; ++picture) // 1 s for a tile, and 2 s more before the first of a picture
        for (int tile = 1; tile <= 4; ++tile) pace.Here(uint64_t(picture + 1), tile, 100 + picture * 6 + tile);
    CHECK(Near(pace.PerWorkHere(1.5), 21.0 / 15)); // from the first tile to the last
    CHECK(!pace.Working() && !pace.Arriving() && Near(pace.PerWork(), 2)); // it says nothing about the rented GPU
    pace.Begin(10, 100, 2);
    CHECK(Near(pace.PerWorkHere(0), 0));
}

TEST(split_takes_all_that_is_left)
{
    std::vector<SplitPicture> const waiting{{1, 10}, {2, 20}};
    SplitNow now{false, 5, 500, 6};
    CHECK(!SplitTakesAll(waiting, now)); // it is not known when the next result would come
    now.thereNext = 35;
    CHECK(SplitTakesAll(waiting, now));
    now.thereNext = 34; // the rented GPU has the first of them sooner
    CHECK(!SplitTakesAll(waiting, now));
    now.thereNext = 1000;
    CHECK(!SplitTakesAll({}, now));
    CHECK(!SplitTakesAll({{1, 10}, {2, 0}}, now)); // the speed here is not known for one of them
    now.hereBusy = -1;
    CHECK(!SplitTakesAll(waiting, now));
}

// The whole of a run, second by second: every picture is made once, and neither side is idle for longer than one picture takes.
TEST(split_shares_a_batch_and_both_end_together)
{
    struct Case
    {
        double here, there, line, starts; // seconds for a picture, for its result to come, and until the rented GPU works
        size_t pictures;
    };
    constexpr size_t kAhead = 5; // the rented GPU has so many at most, with those whose results are to come
    for (Case const c : {Case{10, 2, 0.5, 100, 200}, Case{2, 10, 0.5, 100, 200}, Case{30, 1, 0.5, 60, 50}, Case{5, 5, 0.5, 300, 40}, Case{5, 5, 0.5, 300, 3},
                         Case{12.5, 14, 32, 300, 64}, Case{8, 8, 9, 300, 64}, Case{12, 5, 60, 200, 60}, Case{10, 2, 20, 100, 200}, Case{30, 1, 3, 60, 50}})
    {
        std::vector<uint64_t> there, line, here; // not begun, made and to come, and this PC's
        for (uint64_t id = 1; id <= c.pictures; ++id) there.push_back(id);
        std::set<uint64_t> made;
        SplitPace pace;
        pace.Begin(c.starts + double(c.pictures) * 4, double(c.pictures) * 4, 1); // four tiles each; the estimate knows nothing of `there`
        double hereUntil = 0, thereUntil = 0, lineUntil = 0, hereEnd = 0, thereEnd = 0;
        uint64_t hereHas = 0, thereHas = 0, comes = 0;
        for (double now = 0; now < 5000; now += 0.5)
        {
            if (hereHas && now >= hereUntil)
            {
                CHECK(made.insert(hereHas).second);
                hereHas = 0, hereEnd = now;
            }
            if (comes && now >= lineUntil)
            {
                CHECK(made.insert(comes).second);
                pace.Arrived(comes, 4, now, !line.empty());
                comes = 0, thereEnd = now;
            }
            if (thereHas && now >= thereUntil)
            {
                pace.Progress(thereHas, 4, now);
                line.push_back(thereHas);
                thereHas = 0;
            }
            if (!comes && !line.empty())
            {
                comes = line.front(), lineUntil = now + c.line;
                line.erase(line.begin());
            }
            size_t const coming = line.size() + (comes ? 1 : 0);
            if (!thereHas && !there.empty() && now >= c.starts && coming < kAhead)
            {
                thereHas = there.front(), thereUntil = now + c.there;
                there.erase(there.begin());
            }
            if (!hereHas && here.empty())
            {
                std::vector<SplitPicture> waiting;
                for (uint64_t id : there) waiting.push_back({id, c.here});
                double const begun = thereHas ? 4 : 0, work = begun + double(there.size()) * 4, comingWork = double(coming) * 4;
                SplitNow state{true, 0, pace.Left(work, comingWork + work, now), there.size() + (thereHas ? 1 : 0)};
                if (pace.Arriving()) state.thereNext = pace.Left(begun + 4, comingWork + begun + 4, now);
                if (SplitTakesAll(waiting, state))
                {
                    here.assign(there.rbegin(), there.rend());
                    there.clear();
                }
                else if (uint64_t const id = SplitTake(waiting, state))
                {
                    CHECK(there.back() == id); // all are of one size
                    here.push_back(id);
                    there.pop_back();
                }
            }
            if (!hereHas && !here.empty())
            {
                hereHas = here.front(), hereUntil = now + c.here;
                here.erase(here.begin());
            }
        }
        CHECK(made.size() == c.pictures);
        double const longest = std::max({c.here, c.there, c.line}) + 1;
        if (thereEnd > 0 && hereEnd > 0) CHECK(std::fabs(thereEnd - hereEnd) <= 2 * longest);
        // Sooner than either of the two alone, or as soon.
        double const end = std::max(hereEnd, thereEnd),
                     alone = std::min(c.here * double(c.pictures), c.starts + std::max(c.there, c.line) * double(c.pictures) + std::min(c.there, c.line));
        CHECK(end <= alone + longest);
    }
}

TEST(split_retries_what_failed_on_the_rented_gpu)
{
    CHECK(SplitRetries(RunError::PictureOutOfMemory) && SplitRetries(RunError::PictureTooLarge) && SplitRetries(RunError::PictureEndsWorker));
    CHECK(!SplitRetries(RunError::NoMemoryHere)); // computed and paid for: this PC had no memory to take it
    CHECK(!SplitRetries(RunError::None));
}
