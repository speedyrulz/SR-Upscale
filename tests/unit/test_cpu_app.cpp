// Tests of the app's plain C++ logic: the record read back on a drop (Restore.cpp) and the file queue (Queue.cpp).
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

#include <windows.h>

#include "Buckets.h"
#include "ImageOps.h"
#include "OutputSize.h"
#include "Queue.h"
#include "Restore.h"
#include "test.h"

using namespace srup_app;

namespace {

// A queue file with the given path.
QueueItem Item(std::wstring const& path)
{
    QueueItem q;
    q.path = path;
    return q;
}

std::wstring PathNumber(int n) { return L"C:\\pictures\\folder\\image_" + std::to_wstring(n) + L".png"; }

// What Settings::Normalize makes of options: the ranges the app accepts.
UpscaleOptions Normalized(UpscaleOptions o)
{
    Settings s;
    s.options = o;
    s.showFidelity = true; // hidden, Fidelity is 0
    s.Normalize();
    return s.options;
}

bool SameOptions(UpscaleOptions const& a, UpscaleOptions const& b)
{
    return a.scale == b.scale && a.creativity == b.creativity && a.seed == b.seed && a.fidelity == b.fidelity &&
           a.sharpen == b.sharpen && a.sharpenMethod == b.sharpenMethod && a.colorFix == b.colorFix &&
           a.resize.mode == b.resize.mode && a.resize.width == b.resize.width && a.resize.height == b.resize.height &&
           a.resize.fit == b.resize.fit && a.resize.condition == b.resize.condition;
}

}

TEST(restore_valid_record_round_trips)
{
    RecordSettings r;
    CHECK(ReadRecordSettings(
        R"({"upscale":{"scale":4,"creativity":6,"seed":1234567890123,"overlap":0.4},)"
        R"("options":{"fidelity":0.35,"sharpen":{"amount":0.5,"method":"wavelet"},"color_fix":"adain",)"
        R"("resize":{"mode":"width_and_height","width":1920,"height":1080,"fit":"crop","condition":"always"}}})",
        r));
    CHECK(r.options.scale == 4);
    CHECK(r.options.creativity == 6);
    CHECK(r.options.seed == 1234567890123);
    CHECK(r.hasOverlap && r.overlap == 0.4);
    CHECK(r.options.fidelity == 0.35);
    CHECK(r.options.sharpen == 0.5);
    CHECK(r.options.sharpenMethod == SharpenMethod::Wavelet);
    CHECK(r.options.colorFix == ColorFix::AdaIN);
    CHECK(r.options.resize.mode == ResizeMode::WidthAndHeight);
    CHECK(r.options.resize.width == 1920);
    CHECK(r.options.resize.height == 1080);
    CHECK(r.options.resize.fit == FitMode::Crop);
    CHECK(r.options.resize.condition == ResizeCondition::Always);
    CHECK(SameOptions(r.options, Normalized(r.options)));
}

// A result of 0.5.0, of a rented GPU too: its tiles are those of "Fitted, 0.4.0 and earlier", and it had no Skin tones.
TEST(restore_result_of_0_5_0_keeps_its_tiles)
{
    RecordSettings r;
    CHECK(ReadRecordSettings(
        R"({"upscale":{"scale":2,"creativity":4,"overlap":0.25,"tiling":"fitted-896-1152"},)"
        R"("options":{"fidelity":0,"sharpen":{"amount":0.2,"method":"bilateral"},"resize_back":{"width":640,"height":480},"resize":{"mode":"none"}}})", r));
    CHECK(TilingOf(r, Tiling::Fitted, false) == Tiling::Fitted896 && r.hasOverlap && r.overlap == 0.25);
    CHECK(r.options.output.mode == OutputMode::Original && r.options.skinTones == SkinTones::Off);
    CHECK(ReadRecordSettings(R"({"upscale":{"scale":2,"overlap":0.25,"tiling":"grid1024"}})", r) && TilingOf(r, Tiling::Fitted, false) == Tiling::Grid1024);
    CHECK(ReadRecordSettings(R"({"upscale":{"scale":2,"overlap":0.1,"tiling":"fitted-area-2"}})", r) && TilingOf(r, Tiling::Grid1024, false) == Tiling::Fitted);
}

TEST(settings_hidden_fidelity_is_off)
{
    Settings s;
    s.options.fidelity = 0.35;
    s.Normalize();
    CHECK(!s.showFidelity && s.options.fidelity == 0);
}

TEST(restore_out_of_range_record_is_clamped)
{
    RecordSettings r;
    CHECK(ReadRecordSettings(
        R"({"upscale":{"scale":1e300,"creativity":-5,"seed":1e300,"overlap":99},)"
        R"("options":{"fidelity":7,"sharpen":{"amount":-3},"resize":{"mode":"width","width":0,"height":-1e300}}})", r));
    UpscaleOptions const& o = r.options;
    CHECK(SameOptions(o, Normalized(o)));
    CHECK(o.scale == 1 || o.scale == 2 || o.scale == 4);
    CHECK(o.creativity == 0);
    CHECK(o.seed >= -1);
    CHECK(o.fidelity == 1.0);
    CHECK(o.sharpen == 0.0);
    CHECK(o.resize.width == 16);
    CHECK(o.resize.height == 16);
    CHECK(r.hasOverlap && r.overlap == 0.75);
}

TEST(restore_scale_and_creativity_outside_the_list_are_clamped)
{
    RecordSettings r;
    CHECK(ReadRecordSettings(R"({"upscale":{"scale":3,"creativity":99}})", r));
    CHECK(r.options.scale == 2);
    CHECK(r.options.creativity == 8);
    CHECK(ReadRecordSettings(R"({"upscale":{"scale":-1e300,"creativity":1e300,"seed":-1e300}})", r));
    CHECK(r.options.scale == 2);
    CHECK(r.options.creativity == 8);
    CHECK(r.options.seed == -1);
}

TEST(resize_back_is_read_from_the_record_and_the_settings_file)
{
    RecordSettings r;
    CHECK(ReadRecordSettings(R"({"upscale":{"scale":2},"options":{"resize_back":{"width":640,"height":480}}})", r));
    CHECK(r.options.output.mode == OutputMode::Original);
    CHECK(ReadRecordSettings(R"({"upscale":{"scale":2},"options":{}})", r));
    CHECK(r.options.output.mode == OutputMode::Upscaled);

    // Of 0.5 and before: now it is a choice of Output size. With Advanced off it had no effect, and is not to have one now.
    CHECK(ParseSettings("advanced = true\nresize_back = true\n").options.output.mode == OutputMode::Original);
    CHECK(ParseSettings("advanced = false\nresize_back = true\n").options.output.mode == OutputMode::Upscaled);
    CHECK(ParseSettings("advanced = true\nresize_back = true\noutput_size = width\n").options.output.mode == OutputMode::Width);
}

TEST(output_size_is_read_from_the_record_and_the_settings_file)
{
    for (int i = 0; i < 7; ++i)
    {
        Settings s;
        s.options.output.mode = static_cast<OutputMode>(i);
        s.options.output.pixels = 2500, s.options.output.area = 1234;
        s.options.scaleAuto = (i & 1) != 0;
        s.options.passes = 3;
        Settings const again = ParseSettings(SerializeSettings(s));
        CHECK(again.options.output == s.options.output && again.options.scaleAuto == s.options.scaleAuto && again.options.passes == 3);
        if (!s.options.output.Numbered()) continue;
        RecordSettings r;
        CHECK(ReadRecordSettings("{\"upscale\":{\"scale\":2},\"options\":{" + OutputSizeJson(s.options.output, {2500, 1000}) + "}}", r));
        CHECK(r.options.output.mode == s.options.output.mode && r.options.output.Number() == s.options.output.Number());
    }
}

// Auto beside Output size, which a rented GPU's pictures get too: the smallest scale of the model's that reaches it.
TEST(auto_scale_is_the_smallest_that_reaches_the_size)
{
    OutputSettings out;
    out.mode = OutputMode::LongestSide, out.pixels = 3840;
    CHECK(PickScale({4000, 3000}, out, 7) == 1);
    CHECK(PickScale({4000, 3000}, out, 6) == 2); // no 1x
    CHECK(PickScale({1920, 1080}, out, 7) == 2);
    CHECK(PickScale({1919, 1080}, out, 7) == 4);
    CHECK(PickScale({500, 400}, out, 7) == 4); // not reached
    CHECK((OutputOf({1919, 1080}, {}, out, {1919, 1080}, 4) == PixelSize{3840, 2161}));
    CHECK((OutputOf({500, 400}, {}, out, {500, 400}, 4) == PixelSize{2000, 1600})); // never enlarged
}

TEST(resize_back_gives_the_size_of_the_part_shown)
{
    PixelSize const source{3000, 2000};
    ResizeSettings r;
    CHECK((OriginalSize(source, r) == source));
    r.mode = ResizeMode::LongestSide; // shrunk before the upscale: still the original's size
    r.width = 1000;
    CHECK((OriginalSize(source, r) == source));
    r.mode = ResizeMode::WidthAndHeight;
    r.width = r.height = 1000;
    r.fit = FitMode::Stretch;
    CHECK((OriginalSize(source, r) == source));
    r.fit = FitMode::Crop; // the middle square
    CHECK((OriginalSize(source, r) == PixelSize{2000, 2000}));
    r.mode = ResizeMode::Auto;
    CHECK((OriginalSize(source, r) == PixelSize{}));
}

TEST(resize_back_keeps_a_flat_picture)
{
    std::vector<uint8_t> const large(size_t(64) * 48 * 3, 200);
    std::vector<uint8_t> const back = ResizeRgb8(large.data(), 64, 48, {0, 0, 64, 48}, 32, 24);
    CHECK((back == std::vector<uint8_t>(size_t(32) * 24 * 3, 200)));
}

TEST(queue_append_drops_paths_differing_only_in_case)
{
    Queue q;
    AddPlan plan;
    plan.files.push_back(Item(L"C:\\Pictures\\A.png"));
    plan.files.push_back(Item(L"c:\\pictures\\a.PNG"));
    plan.files.push_back(Item(L"C:\\Pictures\\B.png"));
    plan.files.push_back(Item(L"C:\\Pictures\\A.png"));
    auto ids = q.Add(std::move(plan), false);
    CHECK(ids.size() == 2);
    CHECK(q.Items().size() == 2);
    CHECK(q.Items()[0].path == L"C:\\Pictures\\A.png");
    CHECK(q.Items()[1].path == L"C:\\Pictures\\B.png");
    // A second drop during a run adds only what is new.
    AddPlan more;
    more.files.push_back(Item(L"C:\\PICTURES\\b.png"));
    more.files.push_back(Item(L"C:\\Pictures\\C.png"));
    auto ids2 = q.Add(std::move(more), true);
    CHECK(ids2.size() == 1);
    CHECK(q.Items().size() == 3);
}

TEST(queue_find_after_removals)
{
    Queue q;
    AddPlan plan;
    for (int i = 0; i < 10; ++i) plan.files.push_back(Item(PathNumber(i)));
    auto ids = q.Add(std::move(plan), false);
    CHECK(ids.size() == 10);
    for (uint64_t id : ids)
    {
        QueueItem* f = q.Find(id);
        CHECK(f != nullptr && f->id == id);
    }
    CHECK(q.Find(0) == nullptr);
    CHECK(q.Find(ids.back() + 1) == nullptr);
    CHECK(q.Remove(ids[0]));
    CHECK(q.Remove(ids[5]));
    CHECK(q.Remove(ids[9]));
    CHECK(q.Find(ids[0]) == nullptr);
    CHECK(q.Find(ids[5]) == nullptr);
    CHECK(q.Find(ids[9]) == nullptr);
    for (int i : {1, 2, 3, 4, 6, 7, 8})
    {
        QueueItem* f = q.Find(ids[i]);
        CHECK(f != nullptr && f->id == ids[i] && f->path == PathNumber(i));
    }
    // Ids are not reused: later additions are found too, and a cleared queue finds nothing.
    AddPlan more;
    more.files.push_back(Item(L"C:\\x\\new.png"));
    auto ids2 = q.Add(std::move(more), true);
    CHECK(ids2.size() == 1 && ids2[0] > ids.back());
    CHECK(q.Find(ids2[0]) != nullptr && q.Find(ids2[0])->path == L"C:\\x\\new.png");
    q.Clear();
    CHECK(q.Find(ids[1]) == nullptr);
    CHECK(q.Find(ids2[0]) == nullptr);
}

TEST(queue_find_after_include_skipped)
{
    Queue q;
    AddPlan plan;
    plan.files.push_back(Item(L"C:\\a\\one.png"));
    plan.skipped.push_back(Item(L"C:\\a\\one_upscaled.png"));
    plan.skipped.push_back(Item(L"C:\\a\\two_upscaled.png"));
    auto first = q.Add(std::move(plan), false);
    auto later = q.IncludeSkipped();
    CHECK(first.size() == 1 && later.size() == 2);
    CHECK(q.Items().size() == 3);
    for (uint64_t id : first) CHECK(q.Find(id) != nullptr && q.Find(id)->id == id);
    for (uint64_t id : later) CHECK(q.Find(id) != nullptr && q.Find(id)->id == id);
    CHECK(q.Find(later[1])->path == L"C:\\a\\two_upscaled.png");
}

// Timing only (nothing is asserted on the time): a big folder added to the queue, then a lookup for every id.
TEST(queue_big_folder_timing)
{
    using Clock = std::chrono::steady_clock;
    constexpr int N = 30000;
    AddPlan plan;
    for (int i = 0; i < N; ++i) plan.files.push_back(Item(PathNumber(i)));
    // Some duplicates that differ only in letter case.
    for (int i = 0; i < 100; ++i) plan.files.push_back(Item(L"C:\\PICTURES\\FOLDER\\IMAGE_" + std::to_wstring(i * 7) + L".PNG"));
    Queue q;
    auto t0 = Clock::now();
    auto ids = q.Add(std::move(plan), false);
    auto t1 = Clock::now();
    size_t found = 0;
    for (uint64_t id : ids)
        if (q.Find(id)) ++found;
    auto t2 = Clock::now();
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::printf("  timing: append %d paths (+100 case duplicates) %.1f ms, find %d ids %.1f ms\n", N, ms(t0, t1), N, ms(t1, t2));
    CHECK(ids.size() == size_t(N));
    CHECK(q.Items().size() == size_t(N));
    CHECK(found == size_t(N));
}

// A folder opened again with its earlier results beside the pictures: each result is listed once, however many there are.
// Timing as above.
TEST(queue_skipped_results_are_listed_once)
{
    using Clock = std::chrono::steady_clock;
    constexpr int N = 5000;
    Queue q;
    AddPlan first;
    first.files.push_back(Item(PathNumber(0)));
    q.Add(std::move(first), false);
    AddPlan plan;
    for (int i = 0; i < N; ++i) plan.skipped.push_back(Item(PathNumber(i))); // the first is in the queue
    for (int i = 0; i < 10; ++i) plan.skipped.push_back(Item(L"C:\\PICTURES\\FOLDER\\IMAGE_" + std::to_wstring(i * 7) + L".PNG"));
    AddPlan again = plan;
    auto const t0 = Clock::now();
    CHECK(q.Add(std::move(plan), true).empty());
    std::printf("  timing: %d earlier results %.1f ms\n", N, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    CHECK(q.Skipped().size() == size_t(N) - 1);
    q.Add(std::move(again), true);
    CHECK(q.Skipped().size() == size_t(N) - 1);
    CHECK(q.IncludeSkipped().size() == size_t(N) - 1);
}

// The source name in a result's record is written by whoever made the file: only a plain file name beside the result
// is taken as its original, never a folder, a parent, a drive or an alternate data stream.
TEST(find_original_takes_only_a_plain_file_beside_the_result)
{
    namespace fs = std::filesystem;
    fs::path const dir = fs::temp_directory_path() / (L"srup_find_original_" + std::to_wstring(GetCurrentProcessId()));
    fs::create_directories(dir / L"sub");
    {
        std::ofstream(dir / L"photo.jpg", std::ios::binary) << "x";
    }
    std::wstring const result = (dir / L"photo_upscaled.png").wstring();
    std::string const sha = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"; // SHA-256 of "x"
    CHECK(FindOriginal(result, "photo.jpg", "") == (dir / L"photo.jpg").wstring());
    CHECK(FindOriginal(result, "photo.jpg", sha) == (dir / L"photo.jpg").wstring());
    CHECK(FindOriginal(result, "photo.jpg", std::string(64, '0')).empty()); // another file's hash
    CHECK(FindOriginal(result, "missing.jpg", "").empty());
    CHECK(FindOriginal(result, "..", "").empty());
    CHECK(FindOriginal(result, ".", "").empty());
    CHECK(FindOriginal(result, "sub", "").empty()); // a folder
    CHECK(FindOriginal(result, "..\\photo.jpg", "").empty());
    CHECK(FindOriginal(result, "photo.jpg:stream", "").empty());
    CHECK(FindOriginal(result, "photo\n.jpg", "").empty());
    std::error_code ec;
    fs::remove_all(dir, ec);
}

// Passes: how often a picture is upscaled, each time from the result before.
TEST(passes_are_kept_in_the_settings_file_and_clamped)
{
    Settings s = ParseSettings("scale = 2\n"); // of a version without them
    CHECK(s.options.passes == 1 && !s.options.passesResize && EarlierPasses(s.options) == 0);
    for (int32_t passes = 1; passes <= 5; ++passes)
    {
        s.options.passes = passes;
        s.options.passesResize = passes % 2 == 0;
        CHECK(ParseSettings(SerializeSettings(s)).options == s.options);
    }
    std::pair<char const*, int32_t> const cases[] = {{"passes = 0\n", 1}, {"passes = -3\n", 1}, {"passes = 6\n", 5}, {"passes = 99999999999\n", 5}, {"passes = many\n", 1}};
    for (auto const& [text, passes] : cases)
        CHECK(ParseSettings(text).options.passes == passes);
    s.options.passes = 9;
    s.Normalize();
    CHECK(s.options.passes == 5);
}

TEST(passes_are_read_from_the_record)
{
    RecordSettings r;
    CHECK(ReadRecordSettings(R"({"upscale":{"scale":2},"options":{"passes":{"count":3,"resize_between":true},"resize":{"mode":"none"}}})", r));
    CHECK(r.options.passes == 3 && r.options.passesResize && r.options.scale == 2 && !r.options.twice);
    CHECK(ReadRecordSettings(R"({"upscale":{"scale":2},"options":{"passes":{"count":2,"resize_between":false}}})", r));
    CHECK(r.options.passes == 2 && !r.options.passesResize);
    CHECK(ReadRecordSettings(R"({"upscale":{"scale":2},"options":{}})", r));
    CHECK(r.options.passes == 1 && !r.options.passesResize);
    CHECK(ReadRecordSettings(R"({"upscale":{"scale":2},"options":{"passes":{"count":1e300,"resize_between":1}}})", r));
    CHECK(r.options.passes == 5 && !r.options.passesResize);
}

TEST(passes_multiply_the_size)
{
    UpscaleOptions o;
    o.scale = 2;
    PixelSize const source{300, 200};
    CHECK(PlanInput(source, o).input == source && (PlanInput(source, o).result == PixelSize{600, 400}));
    for (int32_t passes = 1; passes <= 5; ++passes)
    {
        o.passes = passes;
        uint32_t const by = 1u << passes;
        InputPlan const plan = PlanInput(source, o);
        CHECK(EarlierPasses(o) == passes - 1);
        CHECK((plan.result == PixelSize{300 * by, 200 * by}) && plan.modelOutput == plan.result);
        CHECK((plan.input == PixelSize{150 * by, 100 * by}) && plan.scale == 2); // of the last pass
        CHECK(PassInput(source, 0, o) == source);
    }
    o.scale = 1;
    CHECK(PlanInput(source, o).result == source);
    o.scale = 4;
    CHECK((PassInput({65536, 16}, 4, o) == PixelSize{65536u << 8, 16u << 8})); // the largest there is
}

TEST(passes_with_the_resize_between_keep_the_size_of_one)
{
    UpscaleOptions o;
    o.scale = 4;
    o.passes = 5;
    o.passesResize = true;
    PixelSize const source{300, 200};
    for (int32_t pass = 0; pass < 5; ++pass) CHECK(PassInput(source, pass, o) == source);
    CHECK(PlanInput(source, o).input == source && (PlanInput(source, o).result == PixelSize{1200, 800}));
    // Resize before comes once, before the first pass: that is the size gone back to.
    o.resize.mode = ResizeMode::Width;
    o.resize.width = 150;
    o.resize.condition = ResizeCondition::Always;
    CHECK((PlanInput(source, o).input == PixelSize{150, 100}) && (PlanInput(source, o).result == PixelSize{600, 400}));
}

TEST(passes_do_not_count_with_16x_and_auto)
{
    UpscaleOptions o;
    o.passes = 4;
    o.twice = true;
    CHECK(EarlierPasses(o) == 0 && (PlanInput({100, 50}, o).result == PixelSize{1600, 800}) && (PlanInput({100, 50}, o).input == PixelSize{100, 50}));
    UpscaleOptions one;
    one.resize.mode = ResizeMode::Auto;
    UpscaleOptions several = one;
    several.passes = 4;
    CHECK(EarlierPasses(several) == 0);
    InputPlan const a = PlanInput({900, 700}, one), b = PlanInput({900, 700}, several);
    CHECK(a.input == b.input && a.result == b.result && a.scale == b.scale);
}
