// Tests of what the merge of 0.5.1 brought together: the Advanced button and True size of the original, and Passes, Red eye removal and the
// rented GPU of this version.
#include <string>

#include "../../src/app/RedEyes.h"
#include "../../src/app/RemotePlan.h"
#include "../../src/app/Restore.h"
#include "../../src/app/Settings.h"
#include "../../src/app/Sizes.h"
#include "test.h"

using namespace srup_app;

TEST(simple_options_leave_out_passes_and_red_eyes)
{
    UpscaleOptions o;
    o.scale = 4;
    o.creativity = 6;
    o.passes = 3;
    o.passesResize = true;
    o.redEye = true;
    o.smallFaces = true;
    o.resize.mode = ResizeMode::TrueSize;
    UpscaleOptions const simple = SimpleOptions(o);
    CHECK(simple.scale == 4 && simple.creativity == 6);
    CHECK(EarlierPasses(simple) == 0 && !simple.redEye && !simple.smallFaces && simple.resize.mode == ResizeMode::None);
    CHECK(LocalOnlyOf(simple) == LocalOnly::None);
    // Taking the simple ones of a saved picture leaves the hidden choices as they were.
    UpscaleOptions mine = o;
    TakeSimpleOptions(mine, UpscaleOptions{});
    CHECK(mine.passes == 3 && mine.redEye && mine.resize.mode == ResizeMode::TrueSize);
}

TEST(only_this_pc_upscales_so)
{
    UpscaleOptions o;
    CHECK(LocalOnlyOf(o) == LocalOnly::None);
    o.resize.mode = ResizeMode::TrueSize;
    CHECK(LocalOnlyOf(o) == LocalOnly::TrueSize);
    o.passes = 2;
    CHECK(LocalOnlyOf(o) == LocalOnly::Passes);
    o.twice = true; // which has two of its own
    o.resize.mode = ResizeMode::None;
    CHECK(LocalOnlyOf(o) == LocalOnly::Sixteen);
    o.resize.mode = ResizeMode::Auto; // uses neither
    CHECK(LocalOnlyOf(o) == LocalOnly::None);
}

TEST(records_with_passes_or_fixed_red_eyes_need_advanced)
{
    auto const needs = [](std::string const& options) {
        RecordSettings r;
        CHECK(ReadRecordSettings("{\"upscale\":{\"scale\":2},\"options\":{" + options + "}}", r));
        return NeedsAdvanced(r);
    };
    CHECK(!needs(""));
    CHECK(needs("\"passes\":{\"count\":2,\"resize_between\":false}"));
    CHECK(!needs("\"passes\":{\"count\":1,\"resize_between\":false}"));
    CHECK(needs("\"red_eye\":" + RedEyeJson(2)));
    CHECK(!needs("\"red_eye\":" + RedEyeJson(0))); // looked for, and nothing was changed
}
