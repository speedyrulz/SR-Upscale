// The stand-in for vast.ai (src/app/RemoteFake.h) with the real controller, client and session, and the window's rules for
// closing. Time passes up to some hundred times faster.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "../../src/app/RemoteFake.h"
#include "../../src/app/RemotePlan.h"
#include "../../src/engine/area_plan.h"
#include "../../src/worker/tests/remote_common.h"
#include "../../src/worker/wire_parts.h"
#include "test.h"

using namespace srup_app;
using remote_test::FastClock;
namespace fs = std::filesystem;
namespace wire = srup::wire;
using Kind = RunEvent::Kind;
using Script = RemoteFake::Script;

namespace
{
    // The 5 minutes the app tries to connect again are 3 seconds: a busy machine can stop a thread for one.
    constexpr int kSpeed = 100;
    // A second of real time: the run is stopped before the next picture is done.
    constexpr int kSecondTileMs = 1000 * kSpeed;

    struct TempFolder
    {
        fs::path path = fs::temp_directory_path() / ("srup_fake_test_" + std::to_string(std::random_device{}()));
        TempFolder() = default;
        TempFolder(TempFolder const&) = delete;
        TempFolder& operator=(TempFolder const&) = delete;
        ~TempFolder()
        {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
        int Rentals() const // as RemoteHost.cpp looks for them
        {
            int n = 0;
            std::error_code ec;
            for (fs::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec))
            {
                std::string const name = it->path().filename().string();
                n += name.size() == 43 && name.starts_with("srup-") && name.ends_with(".json");
            }
            return n;
        }
    };

    struct Shape
    {
        int width = 0, height = 0, scale = 2, lowBits = 0, creativity = 4;
        bool webp = true;
        std::string tiling = "fitted";
        double overlap = 0.25;
        int jpeg = 0; // the quality asked for; 0: without loss
        bool getsJpeg = true;
    };

    std::vector<uint8_t> Pixels(Shape const& s, uint64_t id)
    {
        std::vector<uint8_t> v(size_t{3} * static_cast<size_t>(s.width) * static_cast<size_t>(s.height));
        std::mt19937 noise(static_cast<unsigned>(id));
        for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<uint8_t>(i % 1500 < 300 ? noise() : i / 30 + id);
        return v;
    }

    // Bit for bit the enlarged picture with its stripes, as the import takes it.
    bool Right(RemoteResult const& r, Shape const& s, uint64_t id, bool ownTones)
    {
        if (!r.pixels || r.width != s.width * s.scale || r.height != s.height * s.scale || r.lowBits != s.lowBits) return false;
        std::vector<uint8_t> const in = Pixels(s, id);
        float const color[3] = {255, 0, 160};
        size_t striped = 0;
        std::vector<uint8_t> packed; // through a JPEG made here; the pictures of these tests are of one part
        uint16_t const* p = r.pixels.get();
        for (int y = 0; y < r.height; ++y)
            for (int x = 0; x < r.width; ++x)
            {
                bool const stripe = RemoteFake::OnStripe(x, y, r.width, r.height);
                float const tone = ownTones ? RemoteFake::OwnTone(x, y) : 1.0f;
                striped += stripe;
                for (size_t c = 0; c < 3; ++c)
                {
                    float const from = in[3 * (static_cast<size_t>(y / s.scale) * static_cast<size_t>(s.width) + static_cast<size_t>(x / s.scale)) + c];
                    float const v = ((stripe ? (from + color[c]) / 2 : from) * tone + 0.25f) / 255.0f;
                    uint8_t hi = 0, lo = 0;
                    wire::to_fixed(&v, 1, s.lowBits, &hi, &lo);
                    if (s.jpeg && s.getsJpeg) packed.push_back(hi);
                    else if (*p++ != static_cast<uint16_t>(hi << 8 | (s.lowBits == 4 ? lo << 4 : lo))) return false;
                }
            }
        if (!packed.empty())
        {
            std::vector<uint8_t> const jpeg = *wire::encode_jpeg(packed.data(), r.width, r.height, s.jpeg);
            if (!wire::decode_part(wire::Codec::Jpeg, jpeg.data(), jpeg.size(), r.width, r.height, packed.data(), size_t{3} * static_cast<size_t>(r.width))) return false;
            for (uint8_t const hi : packed)
                if (*p++ != hi << 8) return false;
        }
        size_t const all = static_cast<size_t>(r.width) * static_cast<size_t>(r.height);
        return striped > all / 6 && striped < all / 3;
    }

    VastLimits Limits()
    {
        VastLimits l;
        l.maxPerHour = 1, l.maxPerRun = 5;
        return l;
    }

    // The window, without a window.
    struct Owner
    {
        std::shared_ptr<TempFolder> folder = std::make_shared<TempFolder>();
        int speed;
        FastClock clock;
        RemoteFake fake;
        RemoteRun run;
        std::map<uint64_t, Shape> shapes;
        std::map<uint64_t, std::vector<Kind>> last;
        std::map<uint64_t, RunProblem> problems;
        std::map<Kind, int> seen;
        std::map<uint64_t, int64_t> tiles; // as the machine counts them
        std::vector<RunEvent> answers;
        std::vector<RemoteBinding> bindings;
        RunEvent ended;
        int wrong = 0;
        double seconds = 0;
        std::function<void(uint64_t, RunTicket)> save = [this](uint64_t, RunTicket t) { run.Saved(t); };
        bool ownTones = false; // of the results

        explicit Owner(Script script = {}, int tileMs = 150, int times = kSpeed) : speed(times), clock(times), fake(script, tileMs, &clock), run(Host()) {}

        RunHost Host()
        {
            RunHost h;
            h.transport = [this] { return fake.Transport(); };
            h.ssh = [this](std::string&) { return std::optional<RunSsh>(fake.Ssh()); };
            h.journal = fake.Journal(folder->path);
            h.clock = &clock;
            h.records = Records();
            // Five seconds of real time for what only a dead line should reach: a busy machine can stop for one.
            int64_t const real = 5000 * speed;
            h.session.deadMs = std::max(h.session.deadMs, real), h.session.pingMs = h.session.deadMs / 4;
            h.session.noProgressMs = std::max(h.session.noProgressMs, 2 * real);
            return h;
        }
        bool Step(int ms = 5)
        {
            RunEvent e;
            if (!run.Next(e, ms)) return false;
            ++seen[e.kind];
            if (e.kind == Kind::Running) tiles[e.picture] = e.total;
            if (e.kind == Kind::Done || e.kind == Kind::Failed || e.kind == Kind::NotDone) last[e.picture].push_back(e.kind), problems[e.picture] = e.problem;
            if (e.kind == Kind::Done)
            {
                if (!Right(e.result, shapes[e.picture], e.picture, ownTones)) ++wrong;
                bindings.push_back(e.result.binding);
                seconds += e.result.seconds;
                save(e.picture, e.ticket);
            }
            else if (e.kind == Kind::Ended) ended = std::move(e);
            else if (e.kind >= Kind::KeyTested && e.kind <= Kind::Destroyed) answers.push_back(std::move(e));
            return true;
        }
        template <typename F>
        bool Until(F const& enough)
        {
            auto const end = std::chrono::steady_clock::now() + std::chrono::milliseconds(remote_test::kPatienceMs);
            while (!enough())
            {
                Step();
                if (std::chrono::steady_clock::now() > end) return false;
            }
            return true;
        }
        bool Finish()
        {
            return Until([&] { return ended.kind == Kind::Ended; });
        }
        // The answer to a request, taken out.
        RunEvent Answer(uint64_t request)
        {
            RunEvent e;
            Until([&] {
                auto const it = std::find_if(answers.begin(), answers.end(), [&](RunEvent const& a) { return a.request == request; });
                if (it == answers.end()) return false;
                e = std::move(*it);
                answers.erase(it);
                return true;
            });
            return e;
        }
        fs::path Records() const { return folder->path / "runs"; }
        // How often the connection was lost in the run that has ended, as its record says: a machine that is back at once is
        // missed by whoever looks at the state now and then. -1: there is no whole record.
        int Lost()
        {
            int n = -1;
            Until([&] {
                std::error_code ec;
                for (fs::directory_iterator it(Records(), ec), end; !ec && it != end; it.increment(ec))
                {
                    std::ifstream in(it->path(), std::ios::binary);
                    std::string const text{std::istreambuf_iterator<char>(in), {}};
                    if (text.find("The run has ended") == std::string::npos) continue; // written last, by a thread of its own
                    n = 0;
                    for (size_t at = 0; (at = text.find("The connection was lost", at)) != std::string::npos; ++at) ++n;
                }
                return n >= 0;
            });
            return n;
        }
        int Count(Kind kind) const
        {
            return static_cast<int>(std::count_if(last.begin(), last.end(), [&](auto const& l) { return l.second.size() == 1 && l.second[0] == kind; }));
        }

        VastNeeds Needs() const
        {
            VastNeeds n;
            n.gpuRamMiB = 8000, n.job.tiles = 10;
            return n;
        }
        std::vector<VastOffer> Offers(VastLimits const& limits = Limits()) { return Answer(run.Search(Needs(), limits)).offers; }

        RunPicture Picture(uint64_t id, Shape const& s)
        {
            shapes[id] = s;
            RunPicture p;
            p.id = id, p.tiles = 1;
            RemotePicture& r = p.picture;
            r.width = s.width, r.height = s.height, r.scale = s.scale, r.lowBits = s.lowBits, r.creativity = s.creativity;
            r.webpInput = r.webpResult = s.webp;
            r.tiling = s.tiling, r.overlap = s.overlap, r.jpegQuality = s.jpeg;
            r.pixels = [s, id] {
                std::vector<uint8_t> const v = Pixels(s, id);
                std::shared_ptr<uint8_t[]> out(new uint8_t[v.size()]);
                std::memcpy(out.get(), v.data(), v.size());
                return RemotePixels(out);
            };
            return p;
        }
        bool Start(std::vector<Shape> const& pictures, std::vector<VastOffer> offers, RemoteLoad const& load = {})
        {
            RunRequest r;
            r.offers = std::move(offers);
            r.limits = Limits(), r.confirmedPerHour = r.limits.maxPerHour, r.confirmedTotal = r.limits.maxPerRun;
            r.image = kWorkerImage, r.load = load, r.modelBytes = ModelBytes(load), r.maxMinutes = kRunMinutes;
            for (Shape const& s : pictures) r.pictures.push_back(Picture(r.pictures.size() + 1, s));
            ended = {}, last.clear(), problems.clear();
            return run.Start(std::move(r)) == RunStart::Ok;
        }
        bool Clean() const { return fake.Running() == 0 && folder->Rentals() == 0 && ended.confirmed && wrong == 0; }
    };
}

TEST(fake_run)
{
    Owner o({}, 400, 80); // slow enough for every kind of progress to be seen: what is not taken in time is left out
    std::vector<VastOffer> const offers = o.Offers();
    CHECK(offers.size() == 3 && std::all_of(offers.begin(), offers.end(), [](VastOffer const& x) { return x.gpuName.starts_with("TEST ") && Selectable(x); }));
    // Parts are 2048 pixels wide: the second one is sent as two and comes back as three, the third one comes back as two.
    CHECK(o.Start({{40, 30, 2, 0}, {2100, 40, 2, 4}, {70, 1100, 2, 8}}, offers));
    CHECK(o.Until([&] { return o.run.State().phase == RunPhase::Working || o.ended.kind == Kind::Ended; }) && o.folder->Rentals() == 1 && o.fake.Running() == 1);
    CHECK(o.Finish() && o.ended.problem.kind == RunError::None && o.Count(Kind::Done) == 3 && o.Clean() && o.fake.Rented() == 1);
    CHECK(o.seen[Kind::Uploading] && o.seen[Kind::Running] && o.seen[Kind::Downloading] && !o.seen[Kind::Watchdog] && o.Lost() == 0);
    RunState const s = o.run.State();
    CHECK(s.finished == 3 && s.cost > 0 && s.cost < 0.2 && s.seconds > 5 && s.offer.gpuName.starts_with("TEST ") && !CannotDestroyItself(s));
    for (RemoteBinding const& b : o.bindings)
        CHECK(b.transformerName == "TEST-int8" && b.vaeName == "TEST-vae" && b.attention == "flash2" && b.timestep == 0.15f && b.int8Path == 1);
    // And another one.
    CHECK(o.Start({{33, 21, 1, 8, 0, false}, {25, 60, 4, 4, 8, false}}, o.Offers()) && o.Finish() && o.Count(Kind::Done) == 2 && o.Clean() && o.fake.Rented() == 2);
    CHECK(o.bindings.size() == 5 && o.bindings[3].timestep == 0.005f && o.bindings[4].timestep == 0.38f);
    CHECK(o.run.Shutdown());
}

// The tiles of 0.4.1, counted by the engine's own plan. Less than 0.10 of overlap counts as that. Narrow pictures: with
// large ones a slow build is silent for so long that the connection counts as dead.
TEST(fake_tiles_by_area)
{
    Owner o({}, 4000, 80);
    CHECK(o.Start({{40, 30, 2, 0, 4, false, "area", 0.1}, {1600, 16, 2, 8, 4, false, "area", 0.1}, {1600, 16, 2, 8, 4, false, "area", 0.05},
                   {1600, 16, 2, 8, 4, false, "fitted", 0.25}}, o.Offers()));
    CHECK(o.Finish() && o.Count(Kind::Done) == 4 && o.Clean() && o.fake.Rented() == 1);
    int64_t planned = 0;
    for (srup::AreaStrip const& s : srup::plan_area(3200, 32, 0.1).strips) planned += s.count;
    CHECK(o.tiles[1] == 1 && planned > 1 && planned != 4 && o.tiles[2] == planned && o.tiles[3] == planned && o.tiles[4] == 4);
}

TEST(fake_models)
{
    struct Row
    {
        RemoteModel model;
        bool taef1, fused;
        VaePrecision precision;
        char const* name;
        srup_variant variant;
        int path;
    };
    for (Row const& r : {Row{RemoteModel::Int8, false, false, VaePrecision::Bf16, "TEST-int8", SRUP_VARIANT_4B, 2},
                         Row{RemoteModel::Flash, true, true, VaePrecision::Fp16, "TEST-flash-int8", SRUP_VARIANT_FLASH, 1},
                         Row{RemoteModel::Bf16, false, true, VaePrecision::Fp16, "TEST-bf16", SRUP_VARIANT_4B, 0}})
    {
        Owner o;
        CHECK(o.Start({{20, 20, 2, 8}}, o.Offers(), LoadFor(r.model, r.taef1, r.precision, r.fused)) && o.Finish() && o.Count(Kind::Done) == 1 && o.Clean());
        if (o.bindings.size() != 1) continue;
        RemoteBinding const& b = o.bindings[0];
        CHECK(b.transformerName == r.name && b.variant == r.variant && b.int8Path == r.path && b.vaeLayout == (r.taef1 ? SRUP_VAE_TAEF1 : SRUP_VAE_BFL));
        CHECK(RemoteModelOf(b.variant, b.precision, b.transformerBytes) == r.model && b.vaePrecision == (r.model == RemoteModel::Bf16 ? SRUP_VAE_FP16 : SRUP_VAE_BF16));
    }
}

TEST(fake_account)
{
    Owner o;
    RunEvent const key = o.Answer(o.run.TestKey());
    CHECK(!key.problem && key.account.credit == 12.34 && key.account.canPay == true);
    // As the Settings dialog does it: an account of its own, and a journal that is never opened.
    VastJournal none{fs::path()};
    VastAccount account;
    std::unique_ptr<VastTransport> const transport = RemoteFake(Script{}, 150, &o.clock).Transport();
    CHECK(!VastClient(*transport, o.clock, none).TestKey(account, {}) && account.credit == 12.34);

    VastLimits limits = Limits();
    limits.maxPerHour = 0.35;
    std::vector<VastOffer> offers = o.Offers(limits);
    CHECK(offers.size() == 2 && offers[0].perHour < 0.32 && offers[1].perHour < 0.32);
    limits.ignoredByHand = {static_cast<uint64_t>(offers[0].machine)};
    CHECK(o.Offers(limits).size() == 1);
    VastNeeds needs = o.Needs();
    needs.gpuRamMiB = 30000;
    offers = o.Answer(o.run.Search(needs, Limits())).offers;
    CHECK(offers.size() == 1 && offers[0].gpuName == "TEST RTX 5090" && offers[0].perHour == 0.45);

    RunEvent const left = o.Answer(o.run.FindLeftovers());
    CHECK(!left.problem && left.leftovers.running.empty() && left.leftovers.possible.empty() && left.leftovers.elsewhere.empty() && o.fake.Rented() == 0);
}

TEST(fake_reads_its_script)
{
    Script const none = RemoteFake::ReadScript(""), odd = RemoteFake::ReadScript(",cuts,,Taken, ");
    CHECK(!none.taken && !none.cut && !none.nodestroy && !none.leftover && !none.slow && !none.failpicture);
    CHECK(!odd.taken && !odd.cut);
    Script const some = RemoteFake::ReadScript("taken, cut ,slow");
    CHECK(some.taken && some.cut && some.slow && !some.nodestroy && !some.leftover && !some.failpicture);
    Script const others = RemoteFake::ReadScript("nodestroy,leftover,failpicture");
    CHECK(others.nodestroy && others.leftover && others.failpicture && !others.taken && !others.cut && !others.slow);
    // Each word sets its own flag and no other.
    constexpr std::pair<char const*, bool Script::*> words[] = {
        {"taken", &Script::taken}, {"cut", &Script::cut}, {"nodestroy", &Script::nodestroy}, {"leftover", &Script::leftover},
        {"slow", &Script::slow}, {"failpicture", &Script::failpicture}, {"nostart", &Script::nostart}, {"nomodel", &Script::nomodel},
        {"nowatchdog", &Script::nowatchdog}, {"nocredit", &Script::nocredit}, {"unclear", &Script::unclear}, {"dead", &Script::dead},
        {"otherkey", &Script::otherkey}, {"mutewatchdog", &Script::mutewatchdog}, {"nomemory", &Script::nomemory}, {"published", &Script::published},
        {"slowline", &Script::slowline}};
    for (auto const& [word, flag] : words)
    {
        Script const one = RemoteFake::ReadScript(word);
        for (auto const& [other, its] : words) CHECK(one.*its == (its == flag));
    }
}

// The worker of kWorkerImage has the interface before this one's: it is not refused, is asked for nothing that it does not know, and its
// result comes as it made it, each part with its own brightness.
TEST(fake_published)
{
    CHECK(RemoteFake::kPublishedApi < SRUP_API_VERSION && RemoteFake::OwnTone(0, 0) != RemoteFake::OwnTone(256, 0));
    Owner o(RemoteFake::ReadScript("published"));
    o.ownTones = true;
    CHECK(o.Start({{200, 150, 2, 8}, {300, 40, 4, 0, 6, false, "area", 0.1}, {180, 160, 2, 4, 2, true, "grid1024"}, {90, 60, 2, 0, 4, true, "area", 0.1, 98, false}},
                  o.Offers()));
    CHECK(o.Finish() && o.ended.problem.kind == RunError::None && o.Count(Kind::Done) == 4 && o.Clean() && o.fake.Rented() == 1);
}

TEST(fake_jpeg)
{
    Owner o(RemoteFake::Script{});
    CHECK(o.Start({{200, 150, 2, 0, 4, true, "area", 0.1, 98}, {90, 60, 2, 0, 4, true, "area", 0.1}}, o.Offers()));
    CHECK(o.Finish() && o.ended.problem.kind == RunError::None && o.Count(Kind::Done) == 2 && o.Clean());
}

TEST(fake_taken)
{
    Owner o(RemoteFake::ReadScript("taken"));
    std::vector<VastOffer> const offers = o.Offers();
    CHECK(o.Start({{20, 20}}, offers) && o.Finish() && o.Count(Kind::Done) == 1 && o.Clean());
    CHECK(o.fake.Rented() == 1 && o.run.State().offer.machine == offers[1].machine && o.Offers().size() == 2);
    // The only one.
    Owner alone(RemoteFake::ReadScript("taken"));
    CHECK(alone.Start({{20, 20}}, {alone.Offers()[0]}) && alone.Finish() && alone.ended.problem.kind == RunError::OffersTaken && alone.Count(Kind::NotDone) == 1);
    CHECK(alone.Clean() && alone.fake.Rented() == 0);
}

TEST(fake_cut)
{
    // The picture is not done yet when there is a connection again, or long done.
    for (int const tileMs : {20000, 500})
    {
        Owner o(RemoteFake::ReadScript("cut"), tileMs, 50);
        CHECK(o.Start({{20, 20, 2, 8}, {30, 20, 2, 4}, {40, 20}}, o.Offers()) && o.Finish());
        CHECK(o.Lost() == 1 && o.Count(Kind::Done) == 3 && o.Clean() && o.fake.Rented() == 1);
    }
}

TEST(fake_failpicture)
{
    Owner o(RemoteFake::ReadScript("failpicture"));
    CHECK(o.Start({{20, 20}, {30, 20}, {40, 20}}, o.Offers()) && o.Finish() && o.ended.problem.kind == RunError::None);
    CHECK(o.Count(Kind::Done) == 2 && o.Count(Kind::Failed) == 1 && o.problems[2].kind == RunError::PictureEngine && o.Clean());
}

TEST(fake_nostart)
{
    Owner o(RemoteFake::ReadScript("nostart"));
    std::vector<VastOffer> const offers = o.Offers();
    int64_t const begin = o.clock.NowMs();
    CHECK(o.Start({{20, 20}, {30, 20}}, offers) && o.Finish() && o.ended.problem.kind == RunError::None && o.Count(Kind::Done) == 2 && o.Clean());
    RunState const s = o.run.State();
    CHECK(o.fake.Rented() == 2 && s.machines == 2 && s.offer.machine == offers[1].machine && o.clock.NowMs() - begin < 10 * 60000);
    CHECK(s.firstFault.kind == RunError::StartFailed && s.firstFault.text == "TEST: it has exited" && s.firstOffer.machine == offers[0].machine);
    CHECK(EndMachinesOf(s, o.ended.problem.kind).first && !EndMachinesOf(s, o.ended.problem.kind).last);
}

TEST(fake_nomodel)
{
    Owner o(RemoteFake::ReadScript("nomodel"));
    std::vector<VastOffer> const offers = o.Offers();
    CHECK(o.Start({{20, 20}, {30, 20}}, offers) && o.Finish() && o.ended.problem.kind == RunError::None && o.Count(Kind::Done) == 2 && o.Clean());
    RunState const s = o.run.State();
    CHECK(o.fake.Rented() == 2 && s.firstFault.kind == RunError::ModelLoad && s.firstFault.code == "engine" && s.firstOffer.machine == offers[0].machine);
}

TEST(fake_nowatchdog)
{
    Owner o(RemoteFake::ReadScript("nowatchdog"), 20000);
    CHECK(o.Start({{20, 20}}, o.Offers()) && o.Until([&] { return o.run.State().phase == RunPhase::Working || o.ended.kind == Kind::Ended; }));
    CHECK(CannotDestroyItself(o.run.State()));
    CHECK(o.Finish() && o.Count(Kind::Done) == 1 && o.seen[Kind::Watchdog] == 1 && o.Clean() && !CannotDestroyItself(o.run.State()));
}

TEST(fake_mutewatchdog)
{
    Owner o(RemoteFake::ReadScript("mutewatchdog"), 20000);
    CHECK(o.Start({{20, 20}}, o.Offers()) && o.Until([&] { return o.run.State().phase == RunPhase::Working || o.ended.kind == Kind::Ended; }));
    CHECK(CannotDestroyItself(o.run.State()) && o.run.State().watchdog == RemoteMachine::Watchdog::Unknown);
    CHECK(o.Finish() && o.Count(Kind::Done) == 1 && o.seen[Kind::Watchdog] == 1 && o.Clean() && !CannotDestroyItself(o.run.State()));
}

TEST(fake_nocredit)
{
    Owner o(RemoteFake::ReadScript("nocredit"));
    CHECK(o.Start({{20, 20}, {30, 20}}, o.Offers()) && o.Finish() && o.ended.problem.kind == RunError::NoCredit && o.ended.problem.status == 400);
    CHECK(o.Count(Kind::NotDone) == 2 && o.fake.Rented() == 0 && o.Clean() && o.run.State().firstFault.kind == RunError::None);
}

TEST(fake_unclear)
{
    Owner o(RemoteFake::ReadScript("unclear"), 150, 5000);
    CHECK(o.Start({{20, 20}}, o.Offers()) && o.Finish() && o.ended.problem.kind == RunError::RentUnclear && !o.ended.confirmed);
    RunState const s = o.run.State();
    CHECK(o.Count(Kind::NotDone) == 1 && s.rented && s.unsettled.size() == 1 && s.unsettled[0].id == 0 && o.fake.Rented() == 0 && o.folder->Rentals() == 1);
    // Nothing else is rented until it is settled, and then everything is as before.
    RunRequest more;
    more.offers = {s.offer}, more.confirmedPerHour = more.confirmedTotal = 1;
    more.pictures.push_back(o.Picture(9, {20, 20}));
    CHECK(o.run.Start(std::move(more)) == RunStart::Unsettled);
    CHECK(o.Until([&] { return o.run.State().unsettled.empty(); }) && o.folder->Rentals() == 0 && !o.run.State().rented);
    CHECK(o.Start({{20, 20}}, o.Offers()) && o.Finish() && o.Count(Kind::Done) == 1 && o.Clean() && o.fake.Rented() == 1);
}

TEST(fake_dead)
{
    // The second picture has many tiles: it is not done yet when the first one is saved.
    Owner o(RemoteFake::ReadScript("dead"), kSecondTileMs);
    CHECK(o.Start({{20, 20}, {4000, 20}, {40, 20}}, o.Offers()));
    CHECK(o.Until([&] { return TroubleOf(o.run.State()) == RemoteTrouble::Lost || o.ended.kind == Kind::Ended; }) && !o.run.State().detail.empty());
    CHECK(TroubleOf(o.run.State()) == RemoteTrouble::Lost);
    CHECK(o.Finish() && o.ended.problem.kind == RunError::NoConnection && o.problems[2].kind == RunError::NoConnection);
    CHECK(o.Count(Kind::Done) == 1 && o.Count(Kind::NotDone) == 2 && o.Lost() == 1 && o.fake.Rented() == 1 && o.Clean());
    CHECK(TroubleOf(o.run.State()) == RemoteTrouble::None && EndMachinesOf(o.run.State(), o.ended.problem.kind).last);
}

TEST(fake_slow)
{
    Owner o(RemoteFake::ReadScript("slow"), 150, 50);
    CHECK(o.Start({{1000, 30}}, o.Offers()) && o.Finish() && o.Count(Kind::Done) == 1 && o.Clean()); // 2000 pixels: two tiles
    CHECK(o.seconds >= 6 && o.seconds < 60);
}

// The results are made long before they are here.
TEST(fake_slowline)
{
    Owner o(RemoteFake::ReadScript("slowline"), 150, 50);
    int64_t const begun = o.clock.NowMs();
    CHECK(o.Start({{20, 20}, {30, 20}, {40, 20}}, o.Offers()) && o.Finish() && o.Count(Kind::Done) == 3 && o.Clean());
    CHECK(o.clock.NowMs() - begun >= 3 * 8000 && o.seconds < 8);
}

TEST(fake_leftover)
{
    Owner o(RemoteFake::ReadScript("leftover"));
    CHECK(o.fake.Running() == 0); // until the journal is opened
    RunEvent const left = o.Answer(o.run.FindLeftovers());
    CHECK(!left.problem && left.leftovers.running.size() == 1 && left.leftovers.possible.empty() && left.leftovers.elsewhere.empty());
    CHECK(o.fake.Running() == 1 && o.folder->Rentals() == 1);
    // Nothing is rented beside it.
    CHECK(o.Start({{20, 20}}, o.Offers()) && o.Finish() && o.ended.problem.kind == RunError::OpenRental && o.fake.Rented() == 0);
    RunEvent const gone = o.Answer(o.run.Destroy(left.leftovers.running));
    CHECK(gone.kind == Kind::Destroyed && !gone.problem && o.fake.Running() == 0 && o.folder->Rentals() == 0);
    CHECK(o.Start({{20, 20}}, o.Offers()) && o.Finish() && o.Count(Kind::Done) == 1 && o.Clean());
}

TEST(fake_otherkey)
{
    auto const folder = std::make_shared<TempFolder>();
    for (int start = 0; start < 3; ++start)
    {
        Owner o(RemoteFake::ReadScript(start < 2 ? "otherkey" : ""));
        o.folder = folder;
        RemoteRun run([&] {
            RunHost h = o.Host();
            h.journal = o.fake.Journal(folder->path);
            return h;
        }());
        auto const answer = [&](uint64_t request) {
            RunEvent e;
            while (request != 0 && run.Next(e, 10000) && e.request != request) {}
            return e;
        };
        RunEvent const left = answer(run.FindLeftovers());
        CHECK(!left.problem && left.leftovers.running.empty() && left.leftovers.possible.size() == 1 && folder->Rentals() == 1 && o.fake.Running() == 0);
        if (left.leftovers.possible.size() != 1) return;
        VastRental const r = left.leftovers.possible[0];
        CHECK(r.OtherKey() && r.Id() != 0 && LeftoverShown(run.State(), false, left.problem.kind, left.leftovers, true) && !LookAgain(left.problem.kind, left.leftovers));
        if (start < 2) continue;
        RunEvent const forgotten = answer(run.Forget(r.Label()));
        CHECK(forgotten.kind == Kind::Forgotten && !forgotten.problem && folder->Rentals() == 0);
    }
}

TEST(fake_stop)
{
    for (bool const atOnce : {false, true})
    {
        Owner o({}, kSecondTileMs);
        CHECK(o.Start({{20, 20}, {30, 20}, {40, 20}, {50, 20}}, o.Offers()));
        CHECK(o.Until([&] { return o.Count(Kind::Done) >= 1 || o.ended.kind == Kind::Ended; }));
        o.run.Stop(atOnce);
        CHECK(o.Finish() && o.ended.problem.kind == RunError::Stopped && o.Clean());
        // Otherwise the others may be waited for: the connection is too young for the controller to know that they are not begun.
        CHECK(o.Count(Kind::Done) + o.Count(Kind::NotDone) == 4 && (!atOnce || o.Count(Kind::NotDone) >= 2));
    }
    // While it starts.
    Owner o({}, kSecondTileMs);
    CHECK(o.Start({{20, 20}}, o.Offers()) && o.Until([&] { return o.fake.Running() == 1; }));
    o.run.Stop(true);
    CHECK(o.Finish() && o.Count(Kind::NotDone) == 1 && o.Clean());
}

// The application is closed while its machine cannot be destroyed, and started again.
TEST(fake_nodestroy_and_shutdown)
{
    auto o = std::make_unique<Owner>(RemoteFake::ReadScript("nodestroy"), 20000, 100);
    std::shared_ptr<TempFolder> const folder = o->folder;
    CHECK(o->Start({{20, 20}, {30, 20}}, o->Offers()) && o->Until([&] { return o->run.State().phase == RunPhase::Working; }));
    CHECK(!o->run.Shutdown(1000)); // 100 seconds of its time: the first try has its answer on a slow machine, too
    CHECK(o->Until([&] { return !o->run.State().running; })); // the last try ends
    RunState const s = o->run.State();
    CHECK(s.unsettled.size() == 1 && s.unsettled[0].last.kind == RunError::VastServer && s.rented);
    CHECK(o->fake.Running() == 1 && folder->Rentals() == 1);
    if (s.unsettled.empty()) return;

    FastClock clock(kSpeed);
    RemoteFake again(Script{}, 150, &clock);
    CHECK(again.Journal(folder->path)->Open().kind == VastError::Kind::InUse && again.Running() == 0); // the other one still runs
    o.reset();
    std::shared_ptr<VastJournal> const journal = again.Journal(folder->path);
    std::unique_ptr<VastTransport> const transport = again.Transport();
    VastClient client(*transport, clock, *journal);
    VastLeftovers const left = client.FindLeftovers({});
    CHECK(!left.error && left.running.size() == 1 && again.Running() == 1);
    if (left.running.size() != 1) return;
    CHECK(left.running[0].Id() == s.unsettled[0].id && left.running[0].Label() == s.unsettled[0].label);
    CHECK(client.Destroy(left.running[0], 60000).outcome == VastDestroyed::Outcome::Destroyed && again.Running() == 0 && folder->Rentals() == 0);
}

// The window is closed in a run whose machine cannot be destroyed at first: the question comes by itself, and the window goes
// when it is not needed any more.
TEST(fake_nodestroy_and_close)
{
    Owner o(RemoteFake::ReadScript("nodestroy"), 20000);
    CHECK(o.Start({{20, 20}, {30, 20}}, o.Offers()) && o.Until([&] { return o.run.State().phase == RunPhase::Working; }));
    RemoteClose close;
    auto const facts = [&] { return FactsOf(o.run.State(), false, false, false); };
    CHECK(close.Requested(facts()) == CloseStep::AskStop);
    close.Agreed();
    int64_t const begin = o.clock.NowMs();
    o.run.Stop(true);
    CloseStep step = CloseStep::Wait;
    CHECK(o.Until([&] { return (step = close.Changed(facts())) != CloseStep::Wait; }) && step == CloseStep::AskGiveUp);
    CHECK(o.clock.NowMs() - begin >= 5 * 60000 && o.run.State().unsettled.size() == 1 && o.fake.Running() == 1 && KeepAwake(o.run.State()));
    CHECK(o.Until([&] { return (step = close.Changed(facts())) != CloseStep::Wait; }) && step == CloseStep::Shutdown);
    CHECK(o.clock.NowMs() - begin >= 7 * 60000 && o.fake.Running() == 0 && o.folder->Rentals() == 0 && o.run.State().unsettled.empty());
    CHECK(o.Finish() && !o.ended.confirmed && o.run.Shutdown());
    close.ShutDown();
    CHECK(close.Changed(facts()) == CloseStep::Close);
}
