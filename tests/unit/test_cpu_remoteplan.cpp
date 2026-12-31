// Tests of the decisions of upscaling on a rented GPU (RemotePlan.cpp). Nothing is connected to and no time passes.
#include <atomic>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "../../src/app/RemotePlan.h"
#include "../../src/app/TouchRules.h"
#include "test.h"
#include "vast_fake.h"

using namespace srup_app;

namespace
{
    constexpr int kLastError = static_cast<int>(RunError::PictureRefused);

    bool Near(double a, double b) { return std::abs(a - b) < 1e-9; }

    VastOffer Offer(int64_t id, double perHour, double cost)
    {
        VastOffer o;
        o.id = id;
        o.perHour = perHour;
        o.estimate.cost = cost;
        return o;
    }

    std::vector<int64_t> Ids(std::vector<VastOffer> const& offers)
    {
        std::vector<int64_t> ids;
        for (VastOffer const& o : offers) ids.push_back(o.id);
        return ids;
    }

    PlannedPicture Planned(int width, int height, int scale, int64_t tiles, double tileArea)
    {
        PlannedPicture p;
        p.width = width;
        p.height = height;
        p.scale = scale;
        p.tiles = tiles;
        p.tileArea = tileArea;
        return p;
    }

    RunState Phase(RunPhase phase, std::string detail = {})
    {
        RunState s;
        s.phase = phase;
        s.detail = std::move(detail);
        return s;
    }

    // ---- the states of a run, as the window's close sees them ----------------------------------------------------

    RunState Running()
    {
        RunState s = Phase(RunPhase::Working);
        s.running = s.rented = true;
        return s;
    }

    // The run is over and its machine is being destroyed.
    RunState Going()
    {
        RunState s = Phase(RunPhase::Destroying);
        s.rented = true;
        return s;
    }

    // The same, after that has failed: `rented` stays.
    RunState Unconfirmed(RunPhase phase = RunPhase::Idle)
    {
        RunState s = Phase(phase);
        s.rented = true;
        s.unsettled.resize(1);
        return s;
    }

    CloseFacts Facts(RunState const& s, bool writing = false, bool unsaved = false, bool late = false)
    {
        return FactsOf(s, writing, unsaved, late);
    }

    CloseFacts Gone(bool unsaved = false) { return Facts(RunState{}, false, unsaved); }

    // A RemoteClose in each state but Open.
    RemoteClose Stopping()
    {
        RemoteClose c;
        CHECK(c.Requested(Facts(Running())) == CloseStep::AskStop);
        c.Agreed();
        return c;
    }
    RemoteClose Trying()
    {
        RemoteClose c;
        CHECK(c.Requested(Facts(Unconfirmed())) == CloseStep::AskGiveUp);
        return c;
    }
    RemoteClose Leaving()
    {
        RemoteClose c;
        CHECK(c.Requested(Gone(true)) == CloseStep::AskUnsaved);
        return c;
    }
    RemoteClose ShuttingDown()
    {
        RemoteClose c = Stopping();
        CHECK(c.Changed(Gone()) == CloseStep::Shutdown);
        return c;
    }

    // A machine of ours that runs, as the client finds it, or as one with another key does not.
    VastLeftovers ARunningMachine(bool otherKey = false)
    {
        vast_fake::FakeClock clock;
        std::map<std::string, VastEntry> stored;
        vast_fake::MemoryJournal journal{stored};
        vast_fake::FakeVast vast{clock};
        VastClient client{vast, clock, journal};
        std::atomic<bool> const cancel{false};
        VastOffer offer = Offer(10, 0.1, 0.2);
        offer.machine = 100;
        offer.diskGb = 30;
        vast.asks[offer.id] = {offer.machine, offer.perHour};
        VastStart start;
        start.candidates = {offer};
        start.confirmedPerHour = 0.2;
        start.confirmedTotal = 0.5;
        start.image = vast_fake::kImage;
        start.sshPublicKey = vast_fake::kSshKey;
        vast.mark = "a";
        CHECK(client.Start(start, cancel).rental.has_value());
        if (otherKey) vast.mark = "b", vast.machines.clear();
        return client.FindLeftovers(cancel);
    }

    std::string Resources()
    {
        std::ifstream f(SRUP_RESOURCES_RESW, std::ios::binary);
        std::ostringstream text;
        text << f.rdbuf();
        return text.str();
    }
}

TEST(plan_worker_image_is_named_by_digest)
{
    std::string_view const image = kWorkerImage;
    size_t const at = image.find("@sha256:");
    CHECK(image.starts_with("ghcr.io/speedyrulz/srup-worker@") && at != std::string_view::npos);
    std::string_view const digest = image.substr(at + 8);
    CHECK(digest.size() == 64 && digest.find_first_not_of("0123456789abcdef") == std::string_view::npos);
}

TEST(plan_gpu_steps_follow_the_settings)
{
    for (RemoteColor kind : {RemoteColor::None, RemoteColor::Model, RemoteColor::Colorizer, RemoteColor::Adapter, RemoteColor::Restorer,
                             RemoteColor::Painter, RemoteColor::Missing})
        for (ColorRestoreMode mode : {ColorRestoreMode::Never, ColorRestoreMode::Auto, ColorRestoreMode::Always})
        {
            UpscaleOptions o;
            o.colorRestore = mode;
            GpuSteps const steps = GpuStepsOf(o, kind);
            bool const heavy = kind == RemoteColor::Colorizer || kind == RemoteColor::Adapter || kind == RemoteColor::Restorer ||
                               kind == RemoteColor::Painter;
            CHECK(steps.color == (heavy && mode != ColorRestoreMode::Never) && !steps.tone && steps.faces == o.smallFaces);
            CHECK(static_cast<bool>(steps) == (steps.color || steps.faces));
        }
    UpscaleOptions o;
    o.smallFaces = true;
    GpuSteps const faces = GpuStepsOf(o, RemoteColor::None);
    CHECK(faces && faces.faces && !faces.tone && !faces.color);
    o.smallFaces = false;
    CHECK(!GpuStepsOf(o, RemoteColor::Model));
    o.tone = true;
    CHECK(GpuStepsOf(o, RemoteColor::None).tone);
    o.toneHighlights = 0;
    CHECK(GpuStepsOf(o, RemoteColor::None).tone);
    o.toneShadows = 0;
    CHECK(!GpuStepsOf(o, RemoteColor::None));
    o.toneHighlights = 0.5;
    CHECK(GpuStepsOf(o, RemoteColor::None).tone);
    o.tone = false;
    CHECK(!GpuStepsOf(o, RemoteColor::None));
}

TEST(plan_without_gpu_steps_leaves_the_rest)
{
    UpscaleOptions o;
    o.tone = true;
    o.colorRestore = ColorRestoreMode::Always;
    o.colorModel = "chroma-1";
    o.sharpen = 0.5;
    CHECK(WithoutGpuSteps(o, {}) == o);
    UpscaleOptions expected = o;
    expected.tone = false;
    CHECK(WithoutGpuSteps(o, {true, false}) == expected);
    expected = o;
    expected.colorRestore = ColorRestoreMode::Never;
    CHECK(WithoutGpuSteps(o, {false, true}) == expected);
    o.smallFaces = true;
    expected = o;
    expected.smallFaces = false;
    CHECK(WithoutGpuSteps(o, {false, false, true}) == expected && !(expected == o));
    expected.tone = false;
    expected.colorRestore = ColorRestoreMode::Never;
    CHECK(WithoutGpuSteps(o, {true, true, true}) == expected);
}

// Pictures that join a run: only a step that the user has not agreed to leave out keeps them out of it.
TEST(plan_steps_not_agreed_to)
{
    GpuSteps const all{true, true, true}, none, faces{false, false, true}, tone{true, false, false};
    CHECK(!all.Without(all) && !none.Without(all) && !faces.Without(faces) && !faces.Without(all));
    CHECK(faces.Without(none).faces && faces.Without(tone).faces && !faces.Without(tone).tone);
    CHECK(!faces.Asked() && tone.Asked() && all.Asked().tone && all.Asked().color && !all.Asked().faces); // of Small face fix it is only said
    GpuSteps const left = all.Without(faces);
    CHECK(left.tone && left.color && !left.faces);
}

// One with a touch-up is not sent, and has not failed either: it waits for a run on this PC, and costs nothing in the estimate.
TEST(plan_touched_up_pictures_wait)
{
    for (PictureRefusal r : {PictureRefusal::None, PictureRefusal::Unreadable, PictureRefusal::TooLarge, PictureRefusal::ResultTooLarge, PictureRefusal::TooManyTiles,
                             PictureRefusal::TooSmall})
        CHECK(!Waits(r));
    CHECK(Waits(PictureRefusal::TouchedUp));
    PlannedPicture const sent = Planned(1000, 1000, 2, 4, 1.0);
    PlannedPicture touched;
    touched.id = 2;
    touched.refusal = PictureRefusal::TouchedUp;
    RemoteLoad const load = LoadFor(RemoteModel::Int8, false, VaePrecision::Fp16, true);
    VastNeeds const with = NeedsFor(RemoteModel::Int8, load, {sent, touched}, 8), without = NeedsFor(RemoteModel::Int8, load, {sent}, 8);
    CHECK(with.job.pictures == 1 && with.job.tiles == without.job.tiles && with.job.bytesUp == without.job.bytesUp && with.job.bytesDown == without.job.bytesDown);
}

// It is made of the finished result, on this PC's card.
TEST(plan_skin_tones_need_a_card_here)
{
    for (SkinTones level : {SkinTones::Auto, SkinTones::High})
    {
        UpscaleOptions o;
        o.skinTones = level;
        UpscaleOptions const before = o;
        CHECK(!WithoutSkin(o, 0) && !WithoutSkin(o, 1) && o == before);
        CHECK(WithoutSkin(o, -1) && o.skinTones == SkinTones::Off);
        o.skinTones = level;
        CHECK(o == before); // nothing else was changed
    }
    UpscaleOptions off;
    off.skinTones = SkinTones::Off;
    CHECK(!WithoutSkin(off, -1) && !WithoutSkin(off, 0)); // nothing to tell of
}

TEST(plan_model_is_one_of_the_published_files)
{
    CHECK(RemoteModelOf(SRUP_VARIANT_4B, SRUP_PRECISION_INT8_CONVROT, 4002479920) == RemoteModel::Int8);
    CHECK(RemoteModelOf(SRUP_VARIANT_FLASH, SRUP_PRECISION_INT8_CONVROT, 2077009336) == RemoteModel::Flash);
    CHECK(RemoteModelOf(SRUP_VARIANT_4B, SRUP_PRECISION_BF16, 7929931224) == RemoteModel::Bf16);
    CHECK(!RemoteModelOf(SRUP_VARIANT_4B, SRUP_PRECISION_INT8_CONVROT, 4002479921));
    CHECK(!RemoteModelOf(SRUP_VARIANT_FLASH, SRUP_PRECISION_INT8_CONVROT, 2077009337));
    CHECK(!RemoteModelOf(SRUP_VARIANT_4B, SRUP_PRECISION_BF16, 7929931225));
    CHECK(!RemoteModelOf(SRUP_VARIANT_OTHER, SRUP_PRECISION_INT8_CONVROT, 4002479920));
    CHECK(!RemoteModelOf(SRUP_VARIANT_FLASH, SRUP_PRECISION_BF16, 2077009336));
    CHECK(!RemoteModelOf(SRUP_VARIANT_4B, SRUP_PRECISION_BF16, 4002479920));
}

TEST(plan_load_for_every_choice)
{
    for (RemoteModel model : {RemoteModel::Int8, RemoteModel::Flash, RemoteModel::Bf16})
        for (bool taef1 : {false, true})
            for (VaePrecision precision : {VaePrecision::Fp16, VaePrecision::Bf16})
                for (bool fused : {false, true})
                {
                    RemoteLoad const load = LoadFor(model, taef1, precision, fused);
                    std::string const name = model == RemoteModel::Int8 ? "int8" : model == RemoteModel::Flash ? "flash-int8" : "bf16";
                    double const bytes = model == RemoteModel::Int8 ? 4002479920.0 : model == RemoteModel::Flash ? 2077009336.0 : 7929931224.0;
                    CHECK(load.model == name);
                    CHECK(load.vae == (taef1 ? "taef1" : "vae"));
                    CHECK(load.vaePrecision == (taef1 || precision == VaePrecision::Bf16 ? "bf16" : "fp16"));
                    CHECK(load.int8Path == (model == RemoteModel::Bf16 || fused ? "auto" : "dequant"));
                    CHECK(ModelBytes(load) == bytes + (taef1 ? 9848636.0 : 167666902.0));
                }
    CHECK(GpuRamMiB(RemoteModel::Int8) == 8000 && GpuRamMiB(RemoteModel::Flash) == 5800 && GpuRamMiB(RemoteModel::Bf16) == 11500);
    CHECK(ModelFactor(RemoteModel::Int8) == 1.0 && ModelFactor(RemoteModel::Flash) == 0.7 && ModelFactor(RemoteModel::Bf16) == 1.55);
}

TEST(plan_picture_sizes)
{
    CHECK(CheckSize(8192, 8192, 1) == PictureRefusal::None);
    CHECK(CheckSize(8192, 8192, 2) == PictureRefusal::None);
    CHECK(CheckSize(8193, 8192, 1) == PictureRefusal::TooLarge);
    CHECK(CheckSize(4096, 4096, 4) == PictureRefusal::None);
    CHECK(CheckSize(4097, 4096, 4) == PictureRefusal::ResultTooLarge);
    CHECK(CheckSize(8192, 8192, 4) == PictureRefusal::ResultTooLarge);
    CHECK(CheckSize(65536, 1024, 2) == PictureRefusal::None);
    CHECK(CheckSize(65537, 1, 1) == PictureRefusal::TooLarge);
    CHECK(CheckSize(1, 65537, 1) == PictureRefusal::TooLarge);
    CHECK(CheckSize(0, 100, 2) == PictureRefusal::Unreadable);
    CHECK(CheckSize(100, 0, 2) == PictureRefusal::Unreadable);
    CHECK(CheckSize(2000000000, 2000000000, 4) == PictureRefusal::TooLarge);
}

TEST(plan_refuses_more_tiles_than_the_machine_holds)
{
    int64_t const most = (int64_t{8} << 30) / 6; // the worker refuses when six bytes a pixel are more than 8 GiB
    CHECK(CheckTiles(0) == PictureRefusal::None);
    CHECK(CheckTiles(int64_t{1} << 28) == PictureRefusal::None); // the largest result, without overlap
    CHECK(CheckTiles(most) == PictureRefusal::None);
    CHECK(CheckTiles(most + 1) == PictureRefusal::TooManyTiles);
}

TEST(plan_low_bits_when_something_is_done_to_the_result)
{
    CHECK(LowBitsFor(UpscaleOptions{}, OutputFormat::Png) == 8); // Sharpen 0.20
    UpscaleOptions plain;
    plain.sharpen = 0;
    CHECK(LowBitsFor(plain, OutputFormat::Png) == 8); // Skin tones is on Auto
    CHECK(WithoutSkin(plain, -1));
    CHECK(LowBitsFor(plain, OutputFormat::Png) == 0);
    UpscaleOptions o = plain;
    o.tone = true; // before the upscale
    CHECK(LowBitsFor(o, OutputFormat::Png) == 0);
    o = plain, o.fidelity = 0.05;
    CHECK(LowBitsFor(o, OutputFormat::Png) == 8);
    o = plain, o.colorFix = ColorFix::Wavelet;
    CHECK(LowBitsFor(o, OutputFormat::Png) == 8);
    o = plain, o.colorRestore = ColorRestoreMode::Auto;
    CHECK(LowBitsFor(o, OutputFormat::Png) == 8);
    for (OutputMode const mode : {OutputMode::Original, OutputMode::LongestSide, OutputMode::ShortestSide, OutputMode::Width, OutputMode::Height, OutputMode::Area})
    {
        o = plain, o.output.mode = mode; // made smaller here
        CHECK(LowBitsFor(o, OutputFormat::Png) == 8);
    }
    o = plain, o.resize.mode = ResizeMode::Auto;
    CHECK(LowBitsFor(o, OutputFormat::Png) == 8);
    o = plain, o.resize.mode = ResizeMode::Width;
    CHECK(LowBitsFor(o, OutputFormat::Png) == 0);
    // Colours before the upscale are left out, and nothing of them is done to the result.
    o = plain, o.colorRestore = ColorRestoreMode::Auto, o.colorModel = "signal-vintage-3";
    CHECK(LowBitsFor(WithoutGpuSteps(o, GpuStepsOf(o, RemoteColor::Painter)), OutputFormat::Png) == 0);
}

// A JPEG does not keep what they hold, and they are most of the download. A lossless file gets them.
TEST(plan_no_low_bits_for_a_jpeg)
{
    UpscaleOptions o;
    CHECK(LowBitsFor(o, OutputFormat::Jpeg) == 0 && LowBitsFor(o, OutputFormat::Webp) == 8);
    o.fidelity = 0.5, o.colorFix = ColorFix::Wavelet, o.output.mode = OutputMode::Original;
    CHECK(LowBitsFor(o, OutputFormat::Jpeg) == 0 && LowBitsFor(o, OutputFormat::Webp) == 8);

    PictureChoices choices{0.1, SRUP_ATTENTION_FLASH2, SRUP_TILING_AREA, true, 0, OutputFormat::Jpeg};
    CHECK(PictureFor(Planned(10, 10, 2, 1, 1.0), choices, o).lowBits == 0);
    choices.format = OutputFormat::Webp;
    CHECK(PictureFor(Planned(10, 10, 2, 1, 1.0), choices, o).lowBits == 8);
}

// The file is made here, of what was fetched, so both lose something: the machine's JPEG is halfway from the file's quality to 100.
TEST(plan_jpeg_from_the_machine)
{
    CHECK(FetchQuality(95) == 98 && FetchQuality(85) == 93 && FetchQuality(98) == 99 && FetchQuality(1) == 51 && FetchQuality(100) == 100);
    UpscaleOptions const o;
    PictureChoices choices{0.1, SRUP_ATTENTION_FLASH2, SRUP_TILING_AREA, true, 0, OutputFormat::Jpeg, 95};
    RemotePicture p = PictureFor(Planned(10, 10, 2, 1, 1.0), choices, o);
    CHECK(p.jpegQuality == 98 && p.lowBits == 0);
    choices.jpegQuality = 0; // it is not only for that file
    p = PictureFor(Planned(10, 10, 2, 1, 1.0), choices, o);
    CHECK(p.jpegQuality == 0 && p.lowBits == 0);
    choices.format = OutputFormat::Png, choices.jpegQuality = 95;
    p = PictureFor(Planned(10, 10, 2, 1, 1.0), choices, o);
    CHECK(p.jpegQuality == 0 && p.lowBits == 8);
}

TEST(plan_tiles_by_their_name)
{
    auto const name = [](srup_tiling t) { return std::string(WireTiling(t) ? WireTiling(t) : "none"); };
    CHECK(name(SRUP_TILING_AREA) == "area" && name(SRUP_TILING_FITTED) == "fitted" && name(SRUP_TILING_GRID1024) == "grid1024");
    CHECK(name(SRUP_TILING_WHOLE) == "none" && name(static_cast<srup_tiling>(99)) == "none");
    CHECK(PictureFor(Planned(10, 10, 2, 1, 1.0), {0.1, SRUP_ATTENTION_FLASH2, SRUP_TILING_WHOLE, true, 0, OutputFormat::Png}, UpscaleOptions{}).tiling.empty()); // not others instead
}

TEST(plan_rents_only_for_tiles_the_worker_knows)
{
    for (bool area : {false, true})
    {
        CHECK(WorkerTakes(SRUP_TILING_FITTED, area) && WorkerTakes(SRUP_TILING_GRID1024, area));
        CHECK(WorkerTakes(SRUP_TILING_AREA, area) == area);
        CHECK(!WorkerTakes(SRUP_TILING_WHOLE, area) && !WorkerTakes(static_cast<srup_tiling>(99), area));
    }
    CHECK(WorkerTakes(SRUP_TILING_AREA) == kWorkerTakesArea);
}

// The keys as MainWindow::JobKey makes them.
TEST(plan_paid_result_stays_whatever_the_colors)
{
    std::wstring const key = L"C:\\models\\int8.safetensors|2|4|0|0.100000|0|1|f|0|v0";
    for (std::wstring const more : {L"", L"|grey", L"|grey?", L"|paint signal-vintage-3?,signal-upscale-3", L"|paint signal-modern-1,signal-upscale-3", L"|paint my-style,"})
        CHECK(SameButColors(key + more, key));
    // Anything else makes other tiles.
    for (std::wstring const more : {L"|taef1", L"|tsignal-tones-2,1.000000,1.000000", L",512,512,0,0", L"|frame 12", L"1", L"|greyish", L"|painted", L"|", L"|grey|taef1",
                                    // a touch-up, after the colours or without them (MainWindow::TouchPart)
                                    L"|touch b1", L"|touch b1,50|by signal-strokes-3", L"|grey|touch b1", L"|paint signal-vintage-3,signal-upscale-3|touch b1"})
        CHECK(!SameButColors(key + more, key));
    CHECK(!SameButColors(key, key + L"|taef1") && !SameButColors(L"C:\\models\\bf16" + key.substr(14) + L"|grey", key) && !SameButColors(L"", key));
    // With other steps before it, of the same tones and size.
    std::wstring const toned = key + L"|tsignal-tones-2,1.000000,1.000000";
    CHECK(SameButColors(toned + L"|paint signal-vintage-3,signal-upscale-3", toned) && !SameButColors(toned + L"|paint signal-vintage-3,signal-upscale-3", key));
}

// The run was for JPEG and the user has gone on to PNG meanwhile, or the other way round: its results are fetched for the one it was
// started with, and saved as that.
TEST(plan_result_is_saved_as_its_run_was_started)
{
    Settings s;
    s.outputFormat = OutputFormat::Jpeg;
    s.jpegQuality = 80;
    s.options.sharpen = 0.5;
    FileChoice const ofRun = FileChoiceOf(s);
    UpscaleOptions const options = s.options;
    CHECK((ofRun == FileChoice{OutputFormat::Jpeg, 80}));

    s.outputFormat = OutputFormat::Png;
    s.jpegQuality = 95;
    s.options.sharpen = 0.1;
    s.outputLocation = OutputLocation::TreeCopy;
    s.advanced = false;
    for (bool test : {false, true})
    {
        {
            WithOptions const its(s, options, ofRun, test);
            CHECK(FileChoiceOf(s) == ofRun && s.options.sharpen == 0.5 && s.advanced && WithOptions::Active());
            CHECK(s.suffix == (test ? L"upscaled_TEST" : L"upscaled"));
            CHECK(s.outputLocation == (test ? OutputLocation::BesideImage : OutputLocation::TreeCopy));
        }
        CHECK((FileChoiceOf(s) == FileChoice{OutputFormat::Png, 95}) && s.options.sharpen == 0.1); // the user's again
        CHECK(!s.advanced && !WithOptions::Active());
        CHECK(s.suffix == L"upscaled" && s.outputLocation == OutputLocation::TreeCopy);
    }
}

// ---- paid results that are not saved ---------------------------------------------------------------------------

TEST(plan_import_that_failed_for_memory_is_kept)
{
    for (int s = 0; s <= SRUP_E_INTERNAL; ++s)
        for (int have = 0; have < 4; ++have)
        {
            srup_status const status = static_cast<srup_status>(s);
            ImportFate const fate = FateOf(status, (have & 1) != 0, (have & 2) != 0);
            CHECK(fate == (status == SRUP_OK                                        ? ImportFate::Imported
                           : status == SRUP_E_HOST_OUT_OF_MEMORY && have == 3 ? ImportFate::Keep
                                                                                    : ImportFate::GiveUp));
        }
}

TEST(plan_what_a_click_does_with_a_paid_result)
{
    for (int i = 0; i < 4; ++i)
    {
        bool const same = (i & 1) != 0, automatic = (i & 2) != 0;
        CHECK(PaidStepOf(PaidKind::None, same, automatic) == PaidStep::None);
        // Other settings: always asked, however it is held.
        CHECK(PaidStepOf(PaidKind::Job, same, automatic) == (!same ? PaidStep::Ask : automatic ? PaidStep::Write : PaidStep::Stays));
        CHECK(PaidStepOf(PaidKind::Raw, same, automatic) == (!same ? PaidStep::Ask : PaidStep::Import)); // also for Save as
        CHECK(SaveFirstOffered(automatic, false) == automatic && !SaveFirstOffered(automatic, true));
    }
}

TEST(plan_only_the_result_asked_about_may_be_lost)
{
    PaidKeys const agreed{{1, L"a"}, {2, L"b"}};
    CHECK(AgreedToLose(agreed, 1, L"a") && AgreedToLose(agreed, 2, L"b"));
    CHECK(!AgreedToLose(agreed, 1, L"b") && !AgreedToLose(agreed, 3, L"a") && !AgreedToLose({}, 1, L"a"));
    CHECK(AgreedToLose(agreed, PaidKeys{}) && AgreedToLose({}, PaidKeys{}));     // nothing is lost
    CHECK(AgreedToLose(agreed, agreed) && AgreedToLose(agreed, {{2, L"b"}}));    // one was removed or saved meanwhile
    CHECK(!AgreedToLose(agreed, {{1, L"a"}, {2, L"c"}}));                        // another result of the same picture
    CHECK(!AgreedToLose(agreed, {{1, L"a"}, {3, L"d"}}) && !AgreedToLose({}, agreed));
}

TEST(plan_save_first)
{
    using Step = SaveFirst::Step;
    PaidKeys const two{{1, L"a"}, {2, L"b"}};
    SaveFirst s;
    CHECK(s.Now() == Step::None);
    s.Written(1, false); // of nothing
    s.Gone(1);
    CHECK(s.Now() == Step::None && s.End().empty());

    s.Begin(two);
    CHECK(s.Now() == Step::Wait);
    s.Written(3, false); // another picture's
    s.Written(1, true);
    CHECK(s.Now() == Step::Wait);
    s.Written(1, false); // it is over for this one
    s.Written(2, true);
    CHECK(s.Now() == Step::Go && s.End() == two && s.Now() == Step::None && s.End().empty());

    // One that is not on the disk stops it, but not before the others are through.
    s.Begin(two);
    s.Written(1, false);
    CHECK(s.Now() == Step::Wait);
    s.Written(2, true);
    CHECK(s.Now() == Step::Stop);
    s.End();

    // Gone with its picture: no failure, and nothing to upscale.
    s.Begin(two);
    s.Gone(2);
    CHECK(s.Now() == Step::Wait);
    s.Written(1, true);
    CHECK(s.Now() == Step::Go && s.End() == (PaidKeys{{1, L"a"}}));
    s.Begin(two);
    s.Gone(1), s.Gone(2);
    CHECK(s.Now() == Step::Go && s.End().empty());
    s.Begin({});
    CHECK(s.Now() == Step::Go);
    s.Begin(two); // an earlier failure counts no more
    s.Written(1, false), s.Gone(2);
    CHECK(s.Now() == Step::Stop);
    s.Begin({{5, L"e"}});
    s.Written(5, true);
    CHECK(s.Now() == Step::Go);

    // Upscaled after that: with other settings than its own, and only while it shows that result.
    CHECK(SaveFirst::Again(L"a", L"a", false) && !SaveFirst::Again(L"a", L"a", true));
    CHECK(!SaveFirst::Again(L"", L"a", false) && !SaveFirst::Again(L"b", L"a", false));
}

// The window's (MainWindow.Remote.cpp), with the places that it fills.
TEST(plan_texts_about_paid_results)
{
    std::string const resources = Resources();
    auto const text = [&](std::string const& name) {
        size_t const at = resources.find("<data name=\"" + name + "\"");
        CHECK(at != std::string::npos);
        if (at == std::string::npos) return std::string();
        size_t const from = resources.find("<value>", at) + 7;
        return resources.substr(from, resources.find("</value>", from) - from);
    };
    auto const has = [](std::string const& t, char const* part) { return t.find(part) != std::string::npos; };
    for (char const* name : {"RemoteHeldLost", "RemotePaidStays", "RemoteReplaceText", "RemoteRemoveText", "RemoteEndHeld"})
        CHECK(has(text(name), "{0}") && !has(text(name), "{1}"));
    for (char const* name : {"RemoteHeld", "RemoteHeldOther", "RemoteHeldFirst", "RemoteHeldAgain", "RemoteSourceHeld", "RemoteReplaceTitle", "RemoteReplaceKeep", "RemoteReplaceSave",
                             "RemoteReplaceYes", "RemoteReplaceNotSaved", "RemoteRemoveTitle", "RemoteRemoveYes"})
        CHECK(!text(name).empty() && !has(text(name), "{"));
    for (char const* name : {"RemoteHeld", "RemoteHeldOther", "RemoteHeldAgain"}) CHECK(has(text(name), "click Upscale") && has(text(name), "remove the picture")); // the ways out
}

TEST(plan_picture_takes_the_plan_and_the_choices)
{
    PictureChoices const choices{0.3, SRUP_ATTENTION_FLASH2, SRUP_TILING_FITTED, false, 1234, OutputFormat::Png};
    UpscaleOptions o;
    o.creativity = 6;
    o.buckets.creativity = 2;
    RemotePicture p = PictureFor(Planned(640, 480, 4, 12, 1.0), choices, o);
    CHECK(p.width == 640 && p.height == 480 && p.scale == 4 && p.creativity == 6);
    CHECK(p.overlap == 0.3 && p.attention == "flash2" && p.tiling == "fitted" && !p.tilePipeline && p.seed == 1234);
    CHECK(p.lowBits == 8 && p.timestep == 0 && !p.exactInput && !p.pixels);

    CHECK(PictureFor(Planned(10, 10, 2, 1, 1.0), {0.1, SRUP_ATTENTION_FLASH2, SRUP_TILING_AREA, true, 0, OutputFormat::Png}, o).tiling == "area");

    o.sharpen = 0;
    o.skinTones = SkinTones::Off;
    PictureChoices other{0.25, SRUP_ATTENTION_MEA, SRUP_TILING_GRID1024, true, 0, OutputFormat::Png};
    p = PictureFor(Planned(10, 10, 2, 1, 1.0), other, o);
    CHECK(p.attention == "mea" && p.tiling == "grid1024" && p.tilePipeline && p.lowBits == 0);
    other.attention = SRUP_ATTENTION_INT8;
    CHECK(PictureFor(Planned(10, 10, 2, 1, 1.0), other, o).attention == "int8");
    o.resize.mode = ResizeMode::Auto;
    CHECK(PictureFor(Planned(10, 10, 2, 1, 1.0), other, o).creativity == 2);
}

TEST(plan_limits_and_needs_of_a_run)
{
    RemoteSettings s;
    s.maxPerHour = 0.8;
    s.maxPerRun = 3;
    s.ignoredFile = L"ignored.txt";
    VastLimits const limits = LimitsOf(s);
    CHECK(limits.maxPerHour == 0.8 && limits.maxPerRun == 3 && limits.ignoredFile == "ignored.txt");
    CHECK(limits.minReliability == 0.98 && limits.idleMinutes == 15 && !limits.datacenterOnly && limits.ignoredByHand.empty());
    CHECK(LimitsOf(RemoteSettings{}).ignoredFile.empty());

    std::vector<PlannedPicture> pictures{Planned(100, 200, 2, 3, 0.4), Planned(300, 100, 4, 2, 1.0), Planned(9000, 9000, 2, 99, 1.0)};
    pictures.back().refusal = PictureRefusal::TooLarge;
    RemoteLoad const load = LoadFor(RemoteModel::Flash, false, VaePrecision::Fp16, true);
    VastNeeds const needs = NeedsFor(RemoteModel::Flash, load, pictures, 0);
    CHECK(needs.job.pictures == 2 && needs.job.tiles == 4); // 3 * 0.4 + 2, rounded up
    CHECK(needs.job.bytesUp == 3 * (20000 + 30000));
    CHECK(needs.job.bytesDown == 4 * (20000 * 4 + 30000 * 16));
    CHECK(NeedsFor(RemoteModel::Flash, load, pictures, 8).job.bytesDown == 6 * (20000 * 4 + 30000 * 16)); // the low bits do not shrink
    CHECK(needs.job.modelBytes == ModelBytes(load) && needs.job.modelFactor == 0.7);
    CHECK(needs.job.userUpMbit == 0 && needs.job.userDownMbit == 0);
    CHECK(needs.gpuRamMiB == 5800 && needs.diskGb == 30 && needs.maxMinutes == kRunMinutes && kRunMinutes == 240);
    CHECK(NeedsFor(RemoteModel::Int8, load, {}, 8).job.pictures == 0);
}

TEST(plan_agreed_stays_within_the_limits)
{
    VastLimits limits; // 0.50 an hour, 2.00 a run
    Agreed a = AgreedFor(Offer(1, 0.2, 0.4), limits);
    CHECK(Near(a.perHour, 0.25) && a.total == 2.0 && Near(a.estimate, 0.6));
    a = AgreedFor(Offer(1, 0.45, 0.02), limits);
    CHECK(a.perHour == 0.5 && Near(a.estimate, 0.07)); // 5 cents more
    a = AgreedFor(Offer(1, 0.5, 1.9), limits);
    CHECK(a.perHour == 0.5 && a.estimate == 2.0);
    for (double price : {0.01, 0.2, 0.4, 0.5})
        for (double cost : {0.0, 0.01, 0.5, 1.5, 2.0})
        {
            a = AgreedFor(Offer(1, price, cost), limits);
            CHECK(a.perHour >= price && a.perHour <= limits.maxPerHour);
            CHECK(a.estimate >= cost && a.estimate <= limits.maxPerRun && a.total == limits.maxPerRun);
        }
}

TEST(plan_stand_ins_are_only_what_was_agreed_to)
{
    std::vector<VastOffer> offers{Offer(1, 0.2, 0.3), Offer(2, 0.2, 0.3), Offer(3, 0.2, 0.3), Offer(4, 0.2, 0.3),
                                  Offer(5, 0.26, 0.3), Offer(6, 0.2, 0.46), Offer(7, 0.25, 0.45)};
    offers[2].overRunLimit = true;
    offers[3].overTimeLimit = true;
    CHECK(Selectable(offers[0]) && !Selectable(offers[2]) && !Selectable(offers[3]));
    Agreed const agreed{0.25, 2.0, 0.45};
    CHECK((Ids(ChosenFirst(offers, 0, agreed)) == std::vector<int64_t>{1, 2, 7}));
    CHECK((Ids(ChosenFirst(offers, 1, agreed)) == std::vector<int64_t>{2, 1, 7}));
    CHECK((Ids(ChosenFirst(offers, 6, agreed)) == std::vector<int64_t>{7, 1, 2}));
    for (size_t chosen : {size_t{2}, size_t{3}, size_t{4}, size_t{5}}) // never what was not agreed to
        CHECK((Ids(ChosenFirst(offers, chosen, agreed)) == std::vector<int64_t>{1, 2, 7}));
    CHECK(ChosenFirst(offers, offers.size(), agreed).empty());
    CHECK(ChosenFirst({}, 0, agreed).empty());
}

TEST(plan_every_error_has_its_text)
{
    std::string const resources = Resources();
    CHECK(!resources.empty());
    CHECK(ErrorTextId(RunError::None).empty());
    std::set<std::wstring> ids;
    for (int i = 1; i <= kLastError; ++i)
    {
        std::wstring_view const id = ErrorTextId(static_cast<RunError>(i));
        CHECK(id.starts_with(L"RemoteErr") && id.size() > 9);
        ids.insert(std::wstring(id));
        std::string name;
        for (wchar_t c : id) name += static_cast<char>(c);
        CHECK(resources.find("<data name=\"" + name + "\"") != std::string::npos);
    }
    CHECK(ids.size() == static_cast<size_t>(kLastError));
    CHECK(ErrorTextId(RunError::Network) == L"RemoteErrNetwork" && ErrorTextId(RunError::Busy) == L"RemoteErrBusy");
    CHECK(ErrorTextId(RunError::NoCredit) == L"RemoteErrNoCredit" && ErrorTextId(RunError::MachineGone) == L"RemoteErrMachineGone");
}

// The window's (MainWindow.Remote.cpp), with the places that it fills.
TEST(plan_texts_about_machines_left)
{
    std::string const resources = Resources();
    auto const text = [&](std::string const& name) {
        size_t const at = resources.find("<data name=\"" + name + "\"");
        CHECK(at != std::string::npos);
        if (at == std::string::npos) return std::string();
        size_t const from = resources.find("<value>", at) + 7;
        return resources.substr(from, resources.find("</value>", from) - from);
    };
    auto const has = [](std::string const& t, char const* part) { return t.find(part) != std::string::npos; };
    for (char const* name : {"RentBarOtherKey", "RentForgetText"}) CHECK(has(text(name), "{0}") && has(text(name), "{1}"));
    for (char const* name : {"RentBarOtherKeyNoId", "RentForgetTextNoId"}) CHECK(has(text(name), "{0}") && !has(text(name), "{1}"));
    for (char const* name : {"RentForgetText", "RentForgetTextNoId", "RemoteCloseLeftText"}) CHECK(has(text(name), "cost money"));
    for (char const* name : {"RentBarForget", "RentForgetTitle", "RentForgetYes", "RentForgetFailed", "RemoteCloseLeftTitle", "RemoteWatchdogUnknown",
                             "RemoteInterrupted", "RemoteInterruptedGoOn", "RemoteTilesHere", "RemoteSkinHere"})
        CHECK(!text(name).empty() && !has(text(name), "{"));
    for (char const* name : {"RemoteInterruptedSince", "RemoteInterruptedSaved"}) CHECK(has(text(name), "{0}"));
    CHECK(has(text("RemoteAskOffer"), "machine {5}"));
    CHECK(!has(text("RemoteErrPriceChanged"), "not rented")); // it was, and its destruction is told by the bar
}

TEST(plan_money_is_rounded_up_to_the_cent)
{
    CHECK(Money(0) == L"$0.00");
    CHECK(Money(0.001) == L"$0.01");
    CHECK(Money(0.07) == L"$0.07");
    CHECK(Money(0.1 + 0.2) == L"$0.30");
    CHECK(Money(2) == L"$2.00");
    CHECK(Money(12.345) == L"$12.35");
    CHECK(Money(100.5) == L"$100.50");
    CHECK(Money(-3) == L"$0.00");
    CHECK(Money(std::numeric_limits<double>::quiet_NaN()) == L"$0.00");
}

TEST(plan_status_line_and_progress_for_each_phase)
{
    CHECK(LineOf(Phase(RunPhase::Idle)) == RemoteLine::Preparing);
    CHECK(LineOf(Phase(RunPhase::Looking)) == RemoteLine::Preparing);
    CHECK(LineOf(Phase(RunPhase::Preparing)) == RemoteLine::Preparing);
    CHECK(LineOf(Phase(RunPhase::Renting)) == RemoteLine::Renting);
    CHECK(LineOf(Phase(RunPhase::Starting, "loading")) == RemoteLine::Starting);
    CHECK(LineOf(Phase(RunPhase::Connecting)) == RemoteLine::Connecting);
    CHECK(LineOf(Phase(RunPhase::Loading, "download model.safetensors")) == RemoteLine::Downloading);
    CHECK(LineOf(Phase(RunPhase::Loading, "verify model.safetensors")) == RemoteLine::Loading);
    CHECK(LineOf(Phase(RunPhase::Loading, "load ")) == RemoteLine::Loading);
    CHECK(LineOf(Phase(RunPhase::Loading)) == RemoteLine::Loading);
    CHECK(LineOf(Phase(RunPhase::Working)) == RemoteLine::Working);
    CHECK(LineOf(Phase(RunPhase::Fetching)) == RemoteLine::Fetching);
    CHECK(LineOf(Phase(RunPhase::Destroying)) == RemoteLine::Destroying);

    for (RunPhase phase : {RunPhase::Idle, RunPhase::Looking, RunPhase::Preparing, RunPhase::Renting, RunPhase::Starting,
                           RunPhase::Connecting, RunPhase::Loading})
        CHECK(ProgressOf(Phase(phase), 1, 4) < 0);
    for (RunPhase phase : {RunPhase::Working, RunPhase::Fetching, RunPhase::Destroying})
    {
        CHECK(ProgressOf(Phase(phase), 1, 4) == 0.25);
        CHECK(ProgressOf(Phase(phase), 0, 4) == 0);
        CHECK(ProgressOf(Phase(phase), 5, 4) == 1);
        CHECK(ProgressOf(Phase(phase), 0, 0) < 0);
    }
}

TEST(plan_trouble_with_the_connection)
{
    auto const state = [](RunPhase phase, bool connected, char const* detail, bool running = true) {
        RunState s = Phase(phase, detail);
        s.connected = connected, s.running = running;
        return s;
    };
    // Only once a try has failed: before that nothing is wrong.
    CHECK(TroubleOf(state(RunPhase::Connecting, false, "")) == RemoteTrouble::None);
    CHECK(TroubleOf(state(RunPhase::Connecting, false, "Connection refused")) == RemoteTrouble::NotYet);
    for (RunPhase phase : {RunPhase::Loading, RunPhase::Working, RunPhase::Fetching})
        for (char const* detail : {"", "Connection reset", "download model.safetensors"})
        {
            CHECK(TroubleOf(state(phase, false, detail)) == RemoteTrouble::Lost);
            CHECK(TroubleOf(state(phase, true, detail)) == RemoteTrouble::None);
            CHECK(TroubleOf(state(phase, false, detail, false)) == RemoteTrouble::None); // the run is over
        }
    // Without a connection because there is none yet, or none any more. What vast.ai says of the start is no trouble.
    for (RunPhase phase : {RunPhase::Idle, RunPhase::Looking, RunPhase::Preparing, RunPhase::Renting, RunPhase::Starting, RunPhase::Destroying})
        CHECK(TroubleOf(state(phase, false, "loading")) == RemoteTrouble::None);
}

TEST(plan_end_names_the_machines_that_did_not_work)
{
    RunState one;
    one.machines = 1;
    RunState two = one;
    two.machines = 2;
    two.firstFault.kind = RunError::NoConnection;

    // The last machine, when the end lies with it, and never without one.
    std::set<int> const its = {int(RunError::MachineGone), int(RunError::MachineStopped), int(RunError::StartTimeout), int(RunError::StartFailed),
                               int(RunError::HostKey), int(RunError::SshRejected), int(RunError::NoConnection), int(RunError::WorkerProtocol),
                               int(RunError::ModelDownload), int(RunError::ModelLoad), int(RunError::DeviceLost), int(RunError::MachineOutOfMemory),
                               int(RunError::EngineFailing), int(RunError::NoProgress), int(RunError::WorkerRestarts)};
    for (int i = 0; i <= kLastError; ++i)
    {
        RunError const why = static_cast<RunError>(i);
        CHECK(EndMachinesOf(one, why).last == (its.count(i) != 0) && EndMachinesOf(two, why).last == (its.count(i) != 0));
        CHECK(!EndMachinesOf(RunState{}, why).last && !EndMachinesOf(RunState{}, why).first);
        // The first one of two is told of however the run ends: done, stopped, or for the same reason again.
        CHECK(!EndMachinesOf(one, why).first && EndMachinesOf(two, why).first);
    }
    // No second one could be had: the run ends for the first one's reason, which is told once. After a Stop it is told.
    RunState alone = one;
    alone.firstFault.kind = RunError::NoConnection;
    CHECK(!EndMachinesOf(alone, RunError::NoConnection).first && EndMachinesOf(alone, RunError::NoConnection).last);
    CHECK(EndMachinesOf(alone, RunError::Stopped).first && !EndMachinesOf(alone, RunError::Stopped).last);
    CHECK(EndMachinesOf(alone, RunError::RentUnclear).first);

    for (int i = 0; i <= kLastError; ++i)
        CHECK(CreditMayHelp(static_cast<RunError>(i)) == (i == int(RunError::NoCredit) || i == int(RunError::MachineStopped)));
}

TEST(plan_warns_of_a_machine_that_cannot_destroy_itself)
{
    using Watchdog = RemoteMachine::Watchdog;
    for (Watchdog watchdog : {Watchdog::Unknown, Watchdog::Ok, Watchdog::NoKey, Watchdog::Failing})
        for (bool rented : {false, true})
            for (bool welcomed : {false, true}) // before it was there, that it has said nothing means nothing
                for (bool connected : {false, true})
                {
                    RunState s;
                    s.watchdog = watchdog;
                    s.rented = rented;
                    s.welcomed = welcomed;
                    s.connected = connected;
                    CHECK(CannotDestroyItself(s) == (rented && (watchdog == Watchdog::NoKey || watchdog == Watchdog::Failing || (watchdog == Watchdog::Unknown && welcomed))));
                }
}

TEST(plan_test_mode_saves_no_choice_about_renting)
{
    RemoteSettings ofFile;
    ofFile.maxPerHour = 0.4;
    ofFile.maxPerRun = 1.5;
    ofFile.ignoredFile = L"C:\\never.txt";
    Settings now;
    now.suffix = L"mine";
    now.jpegQuality = 77;
    now.saveAutomatically = false;
    now.remote.upscaleOn = UpscaleOn::RentedGpu;
    now.remote.maxPerHour = 10;
    now.remote.maxPerRun = 100;
    RemoteSettings const tried = now.remote;

    Settings const test = SettingsToSave(now, ofFile, true);
    CHECK(test.remote == ofFile);
    CHECK(test.suffix == L"mine" && test.jpegQuality == 77 && !test.saveAutomatically); // the rest is saved as ever
    CHECK(now.remote == tried);                               // and the window goes on with what was chosen
    Settings const real = SettingsToSave(now, ofFile, false);
    CHECK(real.remote == tried && real.suffix == L"mine" && real.jpegQuality == 77 && !real.saveAutomatically);
}

TEST(plan_looks_again_unless_only_another_key_helps)
{
    VastLeftovers const none;
    VastLeftovers elsewhere;
    elsewhere.elsewhere.push_back({5, "srup-x"});
    VastLeftovers const running = ARunningMachine();
    CHECK(running.running.size() == 1);
    VastLeftovers possible;
    possible.possible = running.running;
    VastLeftovers const others = ARunningMachine(true); // that one cannot be looked for with this key
    CHECK(others.running.empty() && others.possible.size() == 1 && others.possible[0].OtherKey());
    VastLeftovers both = others;
    both.possible.push_back(running.running[0]);

    for (int i = 0; i <= kLastError; ++i)
    {
        RunError const problem = static_cast<RunError>(i);
        bool const otherKey = problem == RunError::NoKey || problem == RunError::KeyRejected || problem == RunError::OtherKey;
        bool const failed = i != 0 && !otherKey;
        CHECK(OnlyAnotherKeyHelps(problem) == otherKey);
        CHECK(LookAgain(problem, none) == failed);
        CHECK(LookAgain(problem, elsewhere) == failed);
        CHECK(LookAgain(problem, running) == !otherKey);
        CHECK(LookAgain(problem, possible) == !otherKey);
        CHECK(LookAgain(problem, others) == failed);
        CHECK(LookAgain(problem, both) == !otherKey);
    }
}

TEST(plan_leftover_that_the_bar_shows)
{
    VastLeftovers const none, running = ARunningMachine(), others = ARunningMachine(true);
    VastLeftovers elsewhere;
    elsewhere.elsewhere.push_back({5, "srup-x"});
    RunState idle, known;
    known.unsettled.resize(2);
    known.unsettled[1].label = running.running.at(0).Label(); // it has a line of its own
    for (RunError problem : {RunError::None, RunError::Network, RunError::NoKey, RunError::KeyRejected})
    {
        CHECK(!LeftoverShown(idle, false, problem, none, false) && !LeftoverShown(idle, false, problem, elsewhere, false)); // a search that fails is no machine
        CHECK(LeftoverShown(idle, false, problem, running, false) && LeftoverShown(idle, false, problem, others, false));
        CHECK(!LeftoverShown(known, false, problem, running, false) && LeftoverShown(known, false, problem, others, false));
        CHECK(!LeftoverShown(idle, true, problem, running, false) && !LeftoverShown(idle, true, problem, others, false));
    }
    CHECK(!LeftoverShown(idle, false, RunError::JournalInUse, running, false));
    // One is noted, and the search failed: the bar says that it may still be running.
    for (RunError problem : {RunError::Network, RunError::NoKey, RunError::KeyRejected, RunError::Journal, RunError::Internal})
        CHECK(LeftoverShown(idle, false, problem, none, true) && !LeftoverShown(idle, true, problem, none, true));
    for (RunError problem : {RunError::None, RunError::Cancelled, RunError::JournalInUse}) CHECK(!LeftoverShown(idle, false, problem, none, true));
}

TEST(plan_keeps_the_pc_awake_while_a_machine_is_destroyed)
{
    CHECK(!KeepAwake(RunState{}));
    CHECK(!KeepAwake(Running()));
    CHECK(KeepAwake(Going()));
    CHECK(KeepAwake(Unconfirmed(RunPhase::Destroying)));
    for (int i = 0; i <= kLastError; ++i)
    {
        RunState s = Unconfirmed();
        s.unsettled[0].last.kind = static_cast<RunError>(i);
        CHECK(KeepAwake(s) == (s.unsettled[0].last.kind != RunError::NoKey && s.unsettled[0].last.kind != RunError::KeyRejected &&
                               s.unsettled[0].last.kind != RunError::OtherKey));
    }
    RunState s = Unconfirmed(); // one of them is enough
    s.unsettled[0].last.kind = RunError::NoKey;
    s.unsettled.push_back(RunMachine{});
    CHECK(KeepAwake(s));
}

TEST(plan_close_facts)
{
    CloseFacts f = Facts(RunState{});
    CHECK(!f.run && !f.writing && !f.unsettled && !f.destroying && !f.unsaved && !f.late);
    f = Facts(Running(), true, true, true);
    CHECK(f.run && f.writing && !f.unsettled && !f.destroying && f.unsaved && f.late);
    f = Facts(Going());
    CHECK(!f.run && !f.unsettled && f.destroying);
    f = Facts(Phase(RunPhase::Destroying));
    CHECK(f.destroying);
    for (RunPhase phase : {RunPhase::Idle, RunPhase::Destroying})
    {
        f = Facts(Unconfirmed(phase));
        CHECK(!f.run && f.unsettled && !f.destroying);
    }
}

TEST(plan_close_asked_for_the_first_time)
{
    RemoteClose c;
    CHECK(!c.Closing());
    CHECK(c.Requested(Gone()) == CloseStep::Close);
    CHECK(c.Requested(Gone()) == CloseStep::Close && !c.Closing()); // twice
    CHECK(c.Changed(Facts(Running())) == CloseStep::Wait && !c.Closing());
    CHECK(c.Requested(Facts(Running(), true, true)) == CloseStep::AskStop && !c.Closing());
    CHECK(c.Requested(Facts(Running())) == CloseStep::AskStop);
    CHECK(c.Requested(Facts(Running(), false, true)) == CloseStep::AskStop);
    RunState before = Phase(RunPhase::Preparing); // nothing is rented yet
    before.running = true;
    CHECK(c.Requested(Facts(before)) == CloseStep::AskStop);
    before.unsettled.resize(1);
    CHECK(c.Requested(Facts(before)) == CloseStep::AskStop);
    c.Stay();
    CHECK(c.Requested(Gone()) == CloseStep::Close);

    RemoteClose unsettled;
    CHECK(unsettled.Requested(Facts(Unconfirmed(), true, true)) == CloseStep::AskGiveUp && unsettled.Closing());
    for (CloseFacts const& f : {Facts(Going()), Facts(RunState{}, true), Facts(Going(), false, true)})
    {
        RemoteClose waits;
        CHECK(waits.Requested(f) == CloseStep::Wait && waits.Closing());
    }
    RemoteClose unsaved;
    CHECK(unsaved.Requested(Gone(true)) == CloseStep::AskUnsaved && unsaved.Closing());

    RemoteClose agreed = Stopping();
    CHECK(agreed.Closing());
}

// The window has questions of its own (touch-ups, results made here) and asks this again after each "yes", or lets go of all after a "no":
// neither way does it close while a machine can cost money, or before a paid result was asked about.
TEST(plan_close_asked_again_after_the_windows_own_questions)
{
    for (CloseFacts const& f : {Facts(Running()), Facts(Running(), true, true), Facts(Going()), Facts(RunState{}, true), Facts(Unconfirmed()), Gone(true)})
    {
        RemoteClose c;
        CloseStep const first = c.Requested(f);
        CHECK(first != CloseStep::Close && first != CloseStep::Shutdown);
        for (int i = 0; i < 3; ++i)
        {
            CloseStep const step = c.Requested(f);
            CHECK(step != CloseStep::Close && step != CloseStep::Shutdown);
        }
        c.Stay();
        CHECK(c.Closing() == (first == CloseStep::Wait)); // nothing was asked then, and it closes once the machine is gone
        CloseStep const again = c.Requested(f);
        CHECK(again != CloseStep::Close && again != CloseStep::Shutdown);
    }
    // Once the paid ones are agreed to, all of it is over.
    RemoteClose c = Leaving();
    CHECK(c.LoseUnsaved() == CloseStep::Shutdown && c.Closing());
}

// A photo on a rented GPU, or whose result from there is in no file: its touch-up is shown but cannot be changed; the other photos' can.
TEST(plan_touch_up_of_a_rented_picture_waits)
{
    TouchSituation s;
    s.item = s.engine = s.image = true;
    CHECK(WhyNotTouch(s) == TouchBlock::None);
    s.rented = true;
    CHECK(WhyNotTouch(s) == TouchBlock::Rented);
    TouchLook const look = LookOf(TouchBlock::Rented, true);
    CHECK(look.button && look.enabled && look.panel && !look.contents && !look.drawing);
    CHECK(std::wstring(TouchTipKey(TouchBlock::Rented)) == L"TouchUpTipRented");
    s.running = true; // a run on this PC: said first
    CHECK(WhyNotTouch(s) == TouchBlock::Running);
}

TEST(plan_close_while_stopping)
{
    for (CloseFacts const& f : {Facts(Running()), Facts(Going()), Facts(RunState{}, true), Facts(Unconfirmed(), true)})
    {
        RemoteClose c = Stopping();
        CHECK(c.Changed(f) == CloseStep::Wait && c.Closing());
    }
    RemoteClose c = Stopping();
    CHECK(c.Changed(Gone(true)) == CloseStep::AskUnsaved);
    c = Stopping(); // unsaved results are asked for last
    CHECK(c.Changed(Facts(Unconfirmed(), false, true)) == CloseStep::AskGiveUp);
    c = Stopping();
    CHECK(c.Changed(Gone()) == CloseStep::Shutdown && c.Closing());

    // The end of a run whose machine is not confirmed gone: the question comes by itself.
    for (RunPhase phase : {RunPhase::Idle, RunPhase::Destroying})
    {
        c = Stopping();
        CHECK(c.Changed(Facts(Running())) == CloseStep::Wait);
        CHECK(c.Changed(Facts(Going())) == CloseStep::Wait);
        CHECK(c.Changed(Facts(Unconfirmed(phase))) == CloseStep::AskGiveUp);
    }

    // A second X: at once it waits, after 30 s it asks.
    for (CloseFacts const& f : {Facts(Running()), Facts(Going()), Facts(RunState{}, true), Facts(RunState{}, true, false, true)})
    {
        RemoteClose second = Stopping();
        CHECK(second.Requested(f) == CloseStep::Wait && second.Closing());
    }
    for (CloseFacts const& f : {Facts(Running(), false, false, true), Facts(Going(), false, false, true), Facts(Unconfirmed()),
                                Facts(Unconfirmed(), true)})
    {
        RemoteClose second = Stopping();
        CHECK(second.Requested(f) == CloseStep::AskGiveUp);
    }
}

TEST(plan_close_while_a_question_is_open)
{
    for (CloseFacts const& f : {Facts(Running()), Facts(Going()), Facts(RunState{}, true), Facts(Unconfirmed()),
                                Facts(Unconfirmed(RunPhase::Destroying), false, true)})
    {
        RemoteClose c = Trying();
        CHECK(c.Changed(f) == CloseStep::Wait);
        CHECK(c.Requested(f) == CloseStep::Wait && c.Closing());
    }
    RemoteClose c = Trying();
    CHECK(c.Changed(Gone()) == CloseStep::Shutdown); // the machine went while the question was open
    CHECK(c.GiveUp(Facts(Unconfirmed())) == CloseStep::Wait);             // the answer comes too late
    CHECK(c.LoseUnsaved() == CloseStep::Wait);
    c.Stay();
    c.Agreed();
    CHECK(c.Changed(Gone()) == CloseStep::Wait && c.Closing()); // no second Shutdown

    c = Trying();
    CHECK(c.Changed(Gone(true)) == CloseStep::AskUnsaved);
    CHECK(c.GiveUp(Facts(Unconfirmed())) == CloseStep::Wait && c.Closing());

    // Results in memory, or on their way there, are asked for before the window lets go of the machine.
    for (CloseFacts const& f : {Facts(Unconfirmed(), false, true), Facts(Unconfirmed(), true)})
    {
        c = Trying();
        CHECK(c.GiveUp(f) == CloseStep::AskUnsaved && c.Closing());
        CHECK(c.LoseUnsaved() == CloseStep::Shutdown);
        c = Trying();
        CHECK(c.GiveUp(f) == CloseStep::AskUnsaved);
        c.Stay();
        CHECK(!c.Closing() && c.Requested(f) == CloseStep::AskGiveUp);
    }

    c = Trying();
    CHECK(c.LoseUnsaved() == CloseStep::Wait);
    CHECK(c.GiveUp(Facts(Unconfirmed())) == CloseStep::Shutdown);

    c = Trying();
    c.Stay();
    CHECK(!c.Closing());
    CHECK(c.GiveUp(Facts(Unconfirmed())) == CloseStep::Wait);
    CHECK(c.Changed(Gone()) == CloseStep::Wait); // the app stays open
    CHECK(c.Requested(Facts(Unconfirmed())) == CloseStep::AskGiveUp);

    c = Leaving();
    CHECK(c.Changed(Gone(true)) == CloseStep::Wait);
    CHECK(c.Changed(Gone()) == CloseStep::Wait);
    CHECK(c.Requested(Gone(true)) == CloseStep::Wait);
    CHECK(c.GiveUp(Facts(Unconfirmed())) == CloseStep::Wait);
    CHECK(c.LoseUnsaved() == CloseStep::Shutdown);
    c = Leaving();
    c.Stay();
    CHECK(!c.Closing());
    CHECK(c.LoseUnsaved() == CloseStep::Wait);
}

// A machine of an earlier start, which nothing here destroys: it is asked about once, and it does not hold the window.
TEST(plan_close_with_a_leftover)
{
    auto const left = [](bool unsaved = false, bool writing = false) { return FactsOf(RunState{}, writing, unsaved, false, true); };
    CHECK(left().left && !Gone().left && !left().unsettled);
    RemoteClose c;
    CHECK(c.Changed(left()) == CloseStep::Wait && !c.Closing()); // nobody closes
    for (int round = 0; round < 3; ++round) // No, and the next X asks again
    {
        CHECK(c.Requested(left()) == CloseStep::AskLeft && c.Closing());
        for (int i = 0; i < 100; ++i) CHECK(c.Changed(left()) == CloseStep::Wait && c.Closing()); // the timer, with the question open
        CHECK(c.Requested(left()) == CloseStep::Wait);
        c.Stay();
        CHECK(!c.Closing() && c.Changed(left()) == CloseStep::Wait);
    }
    // Yes. What turns up from then on is not asked about.
    CHECK(c.Requested(left()) == CloseStep::AskLeft && c.GiveUp(left()) == CloseStep::Shutdown);
    for (int i = 0; i < 100; ++i) CHECK(c.Changed(left()) == CloseStep::Wait && c.Closing());
    c.ShutDown();
    CHECK(c.Changed(left()) == CloseStep::Close && !c.Closing());

    // It is gone while the question is open.
    c = RemoteClose();
    CHECK(c.Requested(left()) == CloseStep::AskLeft && c.Changed(Gone()) == CloseStep::Shutdown);
    c = RemoteClose();
    CHECK(c.Requested(left(true)) == CloseStep::AskLeft && c.Changed(Gone(true)) == CloseStep::AskUnsaved);

    // Results in memory come after it, and it does not come again after them.
    c = RemoteClose();
    CHECK(c.Requested(left(true)) == CloseStep::AskLeft && c.GiveUp(left(true)) == CloseStep::AskUnsaved);
    for (int i = 0; i < 100; ++i) CHECK(c.Changed(left(true)) == CloseStep::Wait);
    CHECK(c.LoseUnsaved() == CloseStep::Shutdown);
    c = RemoteClose();
    CHECK(c.Requested(left(true)) == CloseStep::AskLeft && c.GiveUp(left(true)) == CloseStep::AskUnsaved);
    c.Stay();
    CHECK(!c.Closing() && c.Requested(left(true)) == CloseStep::AskLeft);

    // What this start has to do comes first.
    c = RemoteClose();
    CHECK(c.Requested(FactsOf(Running(), false, false, false, true)) == CloseStep::AskStop);
    c = RemoteClose();
    CHECK(c.Requested(FactsOf(Unconfirmed(), false, false, false, true)) == CloseStep::AskGiveUp && c.GiveUp(left()) == CloseStep::Shutdown); // one question of the two
    for (CloseFacts const& f : {FactsOf(Going(), false, false, false, true), left(false, true)})
    {
        c = RemoteClose();
        CHECK(c.Requested(f) == CloseStep::Wait && c.Closing() && c.Changed(f) == CloseStep::Wait);
        CHECK(c.Changed(left()) == CloseStep::AskLeft); // now
        for (int i = 0; i < 100; ++i) CHECK(c.Changed(left()) == CloseStep::Wait && c.Requested(left()) == CloseStep::Wait);
        RemoteClose stays = c;
        CHECK(c.GiveUp(left()) == CloseStep::Shutdown);
        stays.Stay();
        CHECK(!stays.Closing());
    }
    // The end of a run that was stopped for the closing.
    c = Stopping();
    CHECK(c.Changed(left(true)) == CloseStep::AskLeft && c.Changed(left(true)) == CloseStep::Wait && c.GiveUp(left(true)) == CloseStep::AskUnsaved);
    c = Stopping();
    CHECK(c.Changed(FactsOf(Unconfirmed(), false, false, false, true)) == CloseStep::AskGiveUp && c.Changed(left()) == CloseStep::Wait);
    CHECK(c.GiveUp(left()) == CloseStep::Shutdown);
}

TEST(plan_close_after_the_shutdown)
{
    RemoteClose c = ShuttingDown();
    CHECK(c.Changed(Gone()) == CloseStep::Wait && c.Closing()); // Shutdown has not returned
    CHECK(c.Requested(Facts(Unconfirmed(), false, false, true)) == CloseStep::Wait);
    c.Stay();
    CHECK(c.GiveUp(Facts(Unconfirmed())) == CloseStep::Wait && c.Closing());
    c.ShutDown();
    CHECK(c.Changed(Facts(RunState{}, true)) == CloseStep::Wait && c.Closing()); // results that arrived are written
    CHECK(c.Changed(Facts(Unconfirmed(), true)) == CloseStep::Wait);
    CHECK(c.Changed(Facts(Unconfirmed(), false, true)) == CloseStep::Close); // nothing is asked any more
    CHECK(!c.Closing());
    CHECK(c.Changed(Gone()) == CloseStep::Wait);

    RemoteClose early;
    early.ShutDown(); // not yet shutting down: nothing
    CHECK(early.Requested(Facts(Running())) == CloseStep::AskStop);
    early.Agreed();
    CHECK(early.Changed(Gone()) == CloseStep::Shutdown);
    CHECK(early.Changed(Gone()) == CloseStep::Wait);
}

// A last result that this PC has no memory for: asked about as long as the machine is not let go, and then the window closes.
TEST(plan_close_with_a_result_that_turns_out_unsaved)
{
    RemoteClose c = Stopping();
    CHECK(c.Changed(Facts(RunState{}, true)) == CloseStep::Wait); // it is imported
    CHECK(c.Changed(Gone(true)) == CloseStep::AskUnsaved && c.Changed(Gone(true)) == CloseStep::Wait);
    RemoteClose stays = c;
    stays.Stay();
    CHECK(!stays.Closing());
    CHECK(c.LoseUnsaved() == CloseStep::Shutdown);

    c = ShuttingDown();
    CHECK(c.Changed(Facts(RunState{}, true)) == CloseStep::Wait);
    CHECK(c.Changed(Gone(true)) == CloseStep::Wait); // Shutdown has not returned
    c.ShutDown();
    CHECK(c.Changed(Gone(true)) == CloseStep::Close && !c.Closing());
}

TEST(plan_exif_chunks)
{
    auto const has = [](std::string const& bytes) {
        std::istringstream file(bytes);
        return HasExifChunk(file);
    };
    auto const png = [](std::string const& type, std::string const& data) {
        return std::string(3, '\0') + char(data.size()) + type + data + "crc!";
    };
    auto const webp = [](std::string const& type, std::string const& data) {
        return type + char(data.size()) + std::string(3, '\0') + data + std::string(data.size() & 1, '\0');
    };
    std::string const p = "\x89PNG\r\n\x1a\n", w = "RIFF1234WEBP";
    CHECK(has(p + png("IHDR", "1234567890123") + png("eXIf", "MM")));
    CHECK(has(p + png("IDAT", "123") + png("eXIf", "MM"))); // also behind the pixels
    CHECK(!has(p + png("IHDR", "1234567890123") + png("IDAT", "eXIf") + png("IEND", "")));
    CHECK(has(w + webp("VP8X", "1234567890") + webp("VP8 ", "123") + webp("EXIF", "MM"))); // an odd size is filled up
    CHECK(!has(w + webp("VP8 ", "EXIF")));
    CHECK(!has("") && !has(p) && !has(p + "abc") && !has("RIFF1234WAVE" + webp("EXIF", "MM")) && !has("\xFF\xD8\xFF\xE1 Exif eXIf"));
    CHECK(!has(p + "\xFF\xFF\xFF\xFF" + "IDAT12")); // cut off
}
