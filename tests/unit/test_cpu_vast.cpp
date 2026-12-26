// Tests of the vast.ai client (Vast.cpp) against a made-up vast.ai in memory. No connection is made and no time passes.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "Vast.h"
#include "json.h"
#include "test.h"
#include "vast_fake.h"

using namespace srup_app;
using namespace vast_fake;
namespace fs = std::filesystem;
using Kind = VastError::Kind;
using Outcome = VastDestroyed::Outcome;

namespace
{
    struct Bench
    {
        FakeClock clock;
        std::map<std::string, VastEntry> stored;
        MemoryJournal journal{stored};
        FakeVast vast{clock};
        VastClient client{vast, clock, journal};
        std::atomic<bool> cancel{false};
        VastStart start;

        Bench()
        {
            for (int i = 0; i < 6; ++i)
            {
                VastOffer o;
                o.id = 10 + i;
                o.machine = 100 + i;
                o.perHour = 0.10 + 0.01 * i;
                o.diskGb = 30;
                o.estimate.cost = 0.2;
                vast.asks[o.id] = {o.machine, o.perHour};
                start.candidates.push_back(o);
            }
            start.confirmedPerHour = 0.2;
            start.confirmedTotal = 0.5;
            start.image = kImage;
            start.sshPublicKey = kSshKey;
        }
        VastStarted Go() { return client.Start(start, cancel); }
        // The rule that must hold after everything: each machine of ours is destroyed or named in the journal.
        bool Accounted()
        {
            vast.Clean();
            for (auto const& [id, m] : vast.machines)
                if (id != kForeignId && m.label != "other" && !journal.entries.count(m.label)) return false;
            return vast.foreignDeletes == 0 && vast.machines.count(kForeignId) == 1;
        }
    };

    std::vector<uint64_t> Ids(std::string const& text)
    {
        std::vector<uint64_t> ids;
        CHECK(ReadVastIgnored(text, ids));
        return ids;
    }
    bool Holds(std::vector<uint64_t> const& ids, uint64_t id) { return std::find(ids.begin(), ids.end(), id) != ids.end(); }

    char const kKeyA[] = "aaaaaaaaaaaaaaaa", kKeyB[] = "bbbbbbbbbbbbbbbb";
    bool Same(VastEntry const& a, VastEntry const& b)
    {
        return a.label == b.label && a.offer == b.offer && a.machine == b.machine && a.perHour == b.perHour && a.time == b.time && a.id == b.id &&
               a.idTime == b.idTime && a.seen == b.seen && a.deleted == b.deleted && a.looks == b.looks && a.missingSince == b.missingSince &&
               a.tried == b.tried && a.foreign == b.foreign && a.unreadable == b.unreadable && a.key == b.key;
    }
    // Another account's key: it shows its own machines and none of ours.
    struct Stranger
    {
        FakeVast vast;
        MemoryJournal journal;
        VastClient client;
        explicit Stranger(Bench& b) : vast(b.clock), journal(b.stored), client(vast, b.clock, journal) { vast.mark = kKeyB; }
    };

    struct TempFolder
    {
        fs::path path = fs::temp_directory_path() / ("srup_vast_test_" + std::to_string(std::random_device{}()));
        TempFolder() { fs::create_directories(path); }
        ~TempFolder()
        {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
        fs::path Write(char const* name, std::string const& text) const
        {
            std::ofstream(path / name, std::ios::binary) << text;
            return path / name;
        }
    };

    VastNeeds Needs()
    {
        VastNeeds n;
        n.gpuRamMiB = 12000;
        n.job.pictures = 10;
        n.job.tiles = 250;
        n.job.bytesUp = 30e6;
        n.job.bytesDown = 400e6;
        n.job.modelBytes = 4.2e9;
        return n;
    }

    // The sample with one field of its first offer written differently.
    std::string With(std::string const& field, std::string const& value)
    {
        std::string s = kSample;
        size_t const at = s.find("\"" + field + "\": ") + field.size() + 4;
        size_t const end = s.find(", \"", at);
        return s.replace(at, end - at, value);
    }
}

TEST(vast_key_is_trimmed_and_checked)
{
    std::string key = " \tabc123\r\n";
    CHECK(CleanVastKey(key) && key == "abc123");
    for (std::string bad : {"", "  ", "a b", "a\nb", "a\r\nX: y", "k\xC3\xA9y"}) CHECK(!CleanVastKey(bad));
}

TEST(vast_ignored_list_takes_any_text)
{
    CHECK(Ids("135918\n38778\r\n160764").size() == 3);
    CHECK((Ids("id;why\n135918;slow\n") == std::vector<uint64_t>{135918}));
    auto const json = Ids(R"({"machines":[{"machine_id":"135918"},{"machine_id":38778.0}]})");
    CHECK(Holds(json, 135918) && Holds(json, 38778));
    CHECK(Holds(Ids("- [ ] **m135918x** bad"), 135918) && Holds(Ids("#00135918"), 135918));
    for (char const* s : {"140,914", "140.914", "140 914", "140\xC2\xA0" "914", "140\xE2\x80\xAF" "914", "140'914", "140\xA0" "914"})
    {
        auto const ids = Ids(s);
        CHECK(Holds(ids, 140914) && Holds(ids, 140) && Holds(ids, 914));
    }
    CHECK(Holds(Ids("1,140,914"), 1140914) && Holds(Ids("1,140,914"), 140914));
    CHECK(!Holds(Ids("140914,140915"), 140914140915));
    // Every space and apostrophe that may stand in a number, and other groupings.
    for (char const* gap : {"_", "\xE2\x80\x87", "\xE2\x80\x88", "\xE2\x80\x89", "\xE2\x80\x8A", "\xE2\x81\x9F", "\xE3\x80\x80", "\xE2\x80\x98", "\xE2\x80\x99", "\xCA\xBC",
                            "\xD9\xAC", "\xC2\xB7", "\xEF\xBC\x8C", "\xEF\xBC\x87", "\xC2\xB4", "\x92", "\xE2\x80\x8B", "\xC2\xAD"})
        CHECK(Holds(Ids(std::string("140") + gap + "914"), 140914));
    std::vector<uint64_t> const unseen = Ids("135918\xE2\x80\x8B" "57253"); // between two numbers
    CHECK(Holds(unseen, 135918) && Holds(unseen, 57253));
    CHECK(Holds(Ids("1,40,914"), 140914) && Holds(Ids("14 09 14"), 140914) && Holds(Ids("140_914"), 140914));
    CHECK(Holds(Ids("\xEF\xBC\x91\xEF\xBC\x94\xEF\xBC\x90\xEF\xBC\x99\xEF\xBC\x91\xEF\xBC\x94"), 140914)); // full width
    CHECK(Holds(Ids("caf\xC3\xA9 135918 \xE9 38778\xF0\x9F\x98\x80" "57253"), 135918) && Holds(Ids("\xE9" "38778"), 38778) && Holds(Ids("\xF0\x9F" "57253"), 57253));
    CHECK(!Holds(Ids("140, 914"), 140914) && !Holds(Ids("140\n914"), 140914));
    CHECK(Ids("").empty() && Ids("none 0").empty() && Ids(std::string(40, '9')).empty());
    CHECK(Holds(Ids("\xEF\xBB\xBF" "135918"), 135918));

    std::string little = "\xFF\xFE", big = "\xFE\xFF", bare;
    for (char c : std::string("135918\r\n140.914"))
    {
        (little += c) += '\0';
        (big += '\0') += c;
        (bare += c) += '\0';
    }
    for (std::string const& s : {little, big}) CHECK(Holds(Ids(s), 135918) && Holds(Ids(s), 140914));
    std::vector<uint64_t> ids;
    CHECK(!ReadVastIgnored(bare, ids));
    CHECK(!ReadVastIgnored(little + "1", ids));
    CHECK(!ReadVastIgnored(std::string("\xFF\xFE\0\0" "1\0\0\0", 8), ids)); // UTF-32
    std::string many;
    for (int i = 0; i < 100000; ++i) many += "123,";
    CHECK(Ids(many).size() == 6);
}

TEST(vast_ignored_file_errors_stop_everything)
{
    TempFolder t;
    Bench b;
    std::vector<uint64_t> ids;
    VastLimits l;
    l.ignoredByHand = {7, 5, 7};
    CHECK(!LoadVastIgnored(l, ids) && ids == (std::vector<uint64_t>{5, 7}));
    l.ignoredFile = t.Write("ok.txt", "9 7");
    CHECK(!LoadVastIgnored(l, ids) && ids == (std::vector<uint64_t>{5, 7, 9}));
    std::vector<fs::path> const bad = {t.path / "none.txt", t.path, t.Write("nul.txt", std::string("12\0" "34", 5)),
                                       t.Write("large.txt", std::string((4u << 20) + 1, ' '))};
    for (fs::path const& f : bad)
    {
        l.ignoredFile = f;
        CHECK(LoadVastIgnored(l, ids).kind == Kind::IgnoredList && ids.empty());
        std::vector<VastOffer> offers;
        CHECK(b.client.Search(Needs(), l, offers, b.cancel).kind == Kind::IgnoredList && offers.empty());
        b.start.limits.ignoredFile = f;
        CHECK(b.Go().error.kind == Kind::IgnoredList);
    }
    CHECK(b.vast.calls.empty() && b.journal.entries.empty());
}

TEST(vast_offers_are_checked_again)
{
    std::vector<VastOffer> o;
    VastLimits limits;
    CHECK(ReadVastOffers(kSample, Needs(), limits, {}, o) && o.size() == 4);
    CHECK(std::is_sorted(o.begin(), o.end(), [](auto const& a, auto const& b) { return a.estimate.cost < b.estimate.cost; }));
    auto const first = std::find_if(o.begin(), o.end(), [](auto const& x) { return x.machine == 160764; });
    CHECK(first != o.end() && first->id == 65328677 && first->gpuName == "RTX 5060 Ti" && first->location == "Hungary, HU" && first->diskGb == 30);

    struct
    {
        char const *field, *value;
    } const bad[] = {{"id", "null"}, {"id", "\"66976191\""}, {"machine_id", "null"}, {"machine_id", "0"}, {"machine_id", "1.5"}, {"machine_id", "\"135918\""},
                     {"verification", "\"unverified\""}, {"verification", "true"}, {"rentable", "false"}, {"rentable", "null"}, {"rented", "true"}, {"is_bid", "true"},
                     {"num_gpus", "2"}, {"gpu_arch", "\"amd\""}, {"cpu_arch", "\"arm64\""}, {"compute_cap", "750"}, {"compute_cap", "900"}, {"cuda_max_good", "12.7"},
                     {"gpu_ram", "11999"}, {"reliability", "0.97"}, {"reliability", "null"}, {"direct_port_count", "0"}, {"disk_space", "29.9"}, {"dph_total", "0"},
                     {"dph_total", "-1"}, {"dph_total", "0.5156"}, {"dph_total", "1e999"}, {"dph_total", "\"0.1\""}, {"duration", "14399"}, {"duration", "null"},
                     {"dlperf", "null"}, {"inet_down_cost", "null"}, {"inet_up_cost", "-1"}};
    for (auto const& b : bad)
    {
        bool const read = ReadVastOffers(With(b.field, b.value), Needs(), limits, {}, o);
        if (!read || o.size() != 3) std::printf("  %s = %s\n", b.field, b.value);
        CHECK(read && o.size() == 3); // only that one is lost
    }
    CHECK(ReadVastOffers(kSample, Needs(), limits, {38778, 135918}, o) && o.size() == 2);
    limits.datacenterOnly = true;
    CHECK(ReadVastOffers(kSample, Needs(), limits, {}, o) && o.empty());
    CHECK(ReadVastOffers(With("hosting_type", "1"), Needs(), limits, {}, o) && o.size() == 1);
    CHECK(ReadVastOffers(With("hosting_type", "null"), Needs(), limits, {}, o) && o.empty());
    CHECK(ReadVastOffers(R"({"offers":[1,null,[],"x",{}]})", Needs(), limits, {}, o) && o.empty());
    for (char const* s : {"", "[]", "{}", "{\"offers\":{}}", "{\"offers\":[", "<html>"}) CHECK(!ReadVastOffers(s, Needs(), limits, {}, o));

    // Too dear or too long is marked, not left out.
    limits = {};
    limits.maxPerRun = 0.0001;
    VastNeeds n = Needs();
    CHECK(ReadVastOffers(kSample, n, limits, {}, o) && o.size() == 4 && o[0].overRunLimit && !o[0].overTimeLimit);
    n.job.tiles = 100000;
    CHECK(ReadVastOffers(kSample, n, limits, {}, o) && o.size() == 4 && o[0].overTimeLimit);
}

TEST(vast_estimate_is_plausible)
{
    VastOffer o;
    o.gpuName = "RTX 5060 Ti";
    o.dlperf = 38.4;
    o.perHour = 0.10;
    o.downMbit = 350;
    o.upMbit = 150;
    o.downPerGb = o.upPerGb = 0.005;
    VastJob job;
    job.tiles = 25;
    job.modelBytes = 4.2e9;
    VastEstimate e = EstimateVast(job, o);
    CHECK(e.tileSeconds > 0.7 && e.tileSeconds < 0.85);
    CHECK(e.seconds > 180 && e.seconds < 480); // the first picture took 2.5 minutes after the start
    CHECK(e.cost > e.traffic && e.traffic > 0.02 && e.traffic < 0.03);

    // The other two cards the README has times for, a stronger one, and one that scores far below its kind.
    auto const tile = [&](char const* name, double score) {
        VastOffer x = o;
        x.gpuName = name;
        x.dlperf = score;
        return EstimateVast(job, x).tileSeconds;
    };
    CHECK(tile("RTX 5090", 198.8) < 0.3 && tile("RTX 4060 Ti", 22.5) > tile("RTX 5060 Ti", 38.4));
    CHECK(tile("RTX 4090", 97) < 0.5 && tile("RTX 3060", 12) > 2 && tile("RTX 5090", 20) > 2);
    CHECK(tile("odd", 0) <= 20 && tile("odd", -5) <= 20 && tile("odd", 1e9) >= 0.1);

    // Pictures overlap: the slowest stage sets the pace. A slow line makes the machine wait.
    job.tiles = 2500;
    job.bytesUp = 300e6;
    job.bytesDown = 4e9;
    job.pictures = 1;
    double const one = EstimateVast(job, o).seconds;
    job.pictures = 100;
    double const hundred = EstimateVast(job, o).seconds;
    CHECK(hundred < one);
    job.userDownMbit = 5;
    CHECK(EstimateVast(job, o).seconds > 2 * hundred);
    CHECK(std::abs(VastCostSoFar(o, 1800, 1e9, 2e9) - (0.05 + 0.015)) < 1e-9);
}

TEST(vast_search_sends_the_filter)
{
    Bench b;
    VastLimits l;
    l.ignoredByHand = {146157, 99999999999999ull};
    std::vector<VastOffer> o;
    CHECK(!b.client.Search(Needs(), l, o, b.cancel) && o.size() == 3); // the fake does not filter
    srup::Json const j = srup::Json::parse(b.vast.calls.at(0).body);
    CHECK(j["dph_total"]["lte"].number() == 0.5 && j["gpu_ram"]["gte"].number() == 12000 && j["allocated_storage"].number() == 30);
    CHECK(j["machine_id"]["notin"].array().size() == 1 && j["type"].str() == "on-demand");
    b.vast.fault = [](auto const&, auto const&) { return Fault::Cut; };
    CHECK(b.client.Search(Needs(), l, o, b.cancel).kind == Kind::BadReply && o.empty());
    int calls = 0;
    b.vast.fault = [&](auto const&, auto const&) { return ++calls < 3 ? Fault::TooMany : Fault::None; };
    CHECK(!b.client.Search(Needs(), l, o, b.cancel) && calls == 3);
    b.vast.fault = [&](auto const&, auto const&) { return Fault::TooMany; };
    VastError const busy = b.client.Search(Needs(), l, o, b.cancel);
    CHECK(busy.kind == Kind::Busy && busy.status == 429 && !busy.text.empty());
}

TEST(vast_key_test_accepts_a_restricted_key)
{
    struct Refusing : FakeVast
    {
        using FakeVast::FakeVast;
        bool all = false;
        VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& c) override
        {
            if (all || path.find("/users/") != std::string::npos) return {State::Answered, all ? 401 : 403, "{\"msg\":\"no\\u0007 per\\nmission\"}", {}};
            return FakeVast::Call(method, path, body, c);
        }
    };
    Bench b;
    VastAccount a;
    CHECK(!b.client.TestKey(a, b.cancel) && a.credit == 12.5 && a.canPay == true);
    Refusing r(b.clock);
    VastClient client(r, b.clock, b.journal);
    CHECK(!client.TestKey(a, b.cancel) && !a.credit && !a.canPay);
    r.all = true;
    VastError const e = client.TestKey(a, b.cancel);
    CHECK(e.kind == Kind::KeyRejected && e.text == "no per mission");

    // The answer that vast.ai documents for a search with a key it does not know.
    struct Unknown : FakeVast
    {
        using FakeVast::FakeVast;
        VastReply Call(char const*, std::string const&, std::string const&, VastStop const&) override
        {
            return Answer(404, R"({"success":false,"error":"auth_error","msg":"Invalid user key"})");
        }
    };
    Unknown u(b.clock);
    std::vector<VastOffer> o;
    CHECK(VastClient(u, b.clock, b.journal).Search(Needs(), VastLimits{}, o, b.cancel).kind == Kind::KeyRejected);
}

TEST(vast_journal_survives_damage)
{
    TempFolder t;
    fs::path const folder = t.path / "new" / "vast";
    std::string label;
    {
        VastJournal j(folder);
        CHECK(!j.Open() && !j.Open());
        CHECK(VastJournal(folder).Open().kind == Kind::InUse); // one owner at a time
        label = j.NewLabel();
        CHECK(label.size() == 38 && j.OurPrefix(label) && label != j.NewLabel());
        CHECK(!j.OurPrefix("srup-0000000000000000-0000000000000000") && !j.OurPrefix(kForeign));
        CHECK(j.Save({label, 1, 2, 0.123, 1800000000, 0, 0}) && j.Save({label, 1, 2, 0.123, 1800000000, 77, 1800000009, false, true, 4, 5}));
        CHECK(!j.Save({"../x", 1, 2, 0.1, 1, 1, 0}));
    }
    std::vector<VastEntry> e;
    std::optional<VastJournal> held(std::in_place, folder);
    VastJournal& j = *held;
    CHECK(!j.Open() && j.OurPrefix(label));
    CHECK(j.Entries(e) && e.size() == 1 && e[0].label == label && e[0].id == 77 && e[0].perHour == 0.123 && e[0].time == 1800000000 && e[0].idTime == 1800000009);
    CHECK(!e[0].seen && e[0].deleted && e[0].looks == 4 && e[0].missingSince == 5 && !e[0].unreadable);
    CHECK(j.Save({label, 1, 2, 0.123, 1800000000, 77, 1800000009, true}) && j.Entries(e) && e.size() == 1 && e[0].seen && !e[0].deleted);
    CHECK(j.Damaged().empty());

    // A damaged entry is still a machine to look for, and what it held is kept.
    std::ofstream(folder / (label + ".json"), std::ios::binary) << "{\"label\": \"sr";
    CHECK(j.Entries(e) && e.size() == 1 && e[0].label == label && e[0].id == 0 && j.Damaged().size() == 1);
    CHECK(fs::file_size(folder / (label + ".json.damaged")) == 13);
    CHECK(j.Entries(e) && e.size() == 1 && !e[0].unreadable && j.Damaged().size() == 1);

    // One that cannot be read for the moment is not damaged, and nothing is written over it.
    std::string const other = j.NewLabel();
    fs::create_directories(folder / (other + ".json"));
    CHECK(j.Entries(e) && e.size() == 2 && j.Damaged().size() == 1);
    for (VastEntry const& x : e) CHECK(x.unreadable == (x.label == other) && j.Save(x) != x.unreadable);
    fs::remove(folder / (other + ".json"));
    for (VastEntry const& x : e) CHECK(j.Save(x) != x.unreadable); // nor when it can be written to again
    held.reset();

    // Without the old install ID the entry still counts.
    std::ofstream(folder / "install-id", std::ios::binary) << "?";
    VastJournal k(folder);
    CHECK(!k.Open() && !k.OurPrefix(label) && k.Damaged().size() == 1 && k.Entries(e) && e.size() == 1);
    CHECK(k.Close(label) && k.Close(label) && k.Entries(e) && e.empty());

    // A file where the folder should be.
    VastJournal none(t.Write("file", "x"));
    CHECK(none.Open().kind == Kind::Journal);
}

TEST(vast_start_rents_one_machine)
{
    TempFolder t;
    Bench b;
    std::optional<VastJournal> journal(std::in_place, t.path);
    VastClient client(b.vast, b.clock, *journal);
    int noted = 0;
    b.vast.before = [&](std::string const& method, std::string const& body) {
        if (method != "PUT") return;
        std::vector<VastEntry> e;
        VastJournal other(t.path); // what a start of the application would find after a crash at this moment
        if (other.Entries(e) && e.size() == 1 && e[0].id == 0 && body.find(e[0].label) != std::string::npos) ++noted;
    };
    VastStarted const s = client.Start(b.start, b.cancel);
    CHECK(!s.error && s.rental && s.rental->Id() == 1000 && s.rental->Machine() == 100 && s.offer.id == 10 && noted == 1);
    CHECK(s.ssh.size() == 2 && s.ssh[0].host == "203.0.113.7" && s.ssh[0].port == 40022 && s.ssh[1].host == "ssh5.vast.ai" && s.ssh[1].port == 12345);
    CHECK(b.vast.Ours() == 1 && b.vast.machines[1000].ssh && b.clock.ms < 90000);
    for (auto const& c : b.vast.calls)
        if (c.method == "PUT")
        {
            srup::Json const j = srup::Json::parse(c.body);
            CHECK(j["image"].str() == kImage && j["disk"].number() == 30 && j["runtype"].str() == "ssh_direct" && j["cancel_unavail"].boolean());
            CHECK(j["target_state"].str() == "running" && j["label"].str() == s.rental->Label());
            CHECK(j["onstart"].str() == "export SRUP_MAX_MINUTES=240 SRUP_IDLE_MINUTES=15 SRUP_FIRST_CONTACT_MINUTES=30\n/opt/srup/bin/srup-start\n");
        }
        else if (c.method == "POST") CHECK(srup::Json::parse(c.body)["ssh_key"].str() == "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA test");

    // A later start of the application finds it by the journal and the label, and destroys it.
    VastJournal again(t.path);
    VastClient later(b.vast, b.clock, again);
    VastLeftovers const none = later.FindLeftovers(b.cancel); // the first one still has it
    CHECK(none.error.kind == Kind::InUse && none.running.empty() && none.possible.empty() && none.elsewhere.empty());
    CHECK(later.Start(b.start, b.cancel).error.kind == Kind::InUse && later.Destroy(*s.rental, 1000).last.kind == Kind::InUse && b.vast.Ours() == 1);
    journal.reset();
    VastLeftovers const l = later.FindLeftovers(b.cancel);
    CHECK(!l.error && l.running.size() == 1 && l.possible.empty() && l.elsewhere.empty() && l.running[0].Label() == s.rental->Label());
    CHECK(later.Start(b.start, b.cancel).error.kind == Kind::OpenRental && b.vast.Count("PUT") == 1);
    CHECK(later.Destroy(l.running[0], 60000).outcome == Outcome::Destroyed && b.vast.Ours() == 0 && b.vast.foreignDeletes == 0);
    std::vector<VastEntry> e;
    CHECK(again.Entries(e) && e.empty());
    for (auto const& f : fs::directory_iterator(t.path)) CHECK(f.path().filename() == "install-id" || f.path().filename() == "lock");
}

TEST(vast_start_refuses_bad_values)
{
    std::vector<std::function<void(VastStart&)>> const changes = {
        [](VastStart& s) { s.image = "ghcr.io/speedyrulz/srup-worker:0.4.0"; },
        [](VastStart& s) { s.image += "a"; },
        [](VastStart& s) { s.sshPublicKey = "ssh-ed25519 AAAA\nssh-rsa BBBB"; },
        [](VastStart& s) { s.sshPublicKey = "-----BEGIN OPENSSH PRIVATE KEY-----"; },
        [](VastStart& s) { s.confirmedPerHour = 0.51; },
        [](VastStart& s) { s.confirmedTotal = 2.01; },
        [](VastStart& s) { s.confirmedPerHour = std::nan(""); }};
    for (auto const& change : changes)
    {
        Bench b;
        change(b.start);
        CHECK(b.Go().error.kind == Kind::BadRequest && b.vast.calls.empty());
    }
    Bench b;
    b.start.confirmedPerHour = 0.05; // below every candidate
    CHECK(b.Go().error.kind == Kind::NoOffer && b.vast.calls.empty());
    b.start.confirmedPerHour = 0.2;
    b.start.confirmedTotal = 0.1;
    CHECK(b.Go().error.kind == Kind::NoOffer && b.vast.calls.empty());
    b.start.confirmedTotal = 0.5;
    b.journal.full = true;
    CHECK(b.Go().error.kind == Kind::Journal && b.vast.calls.empty());
}

TEST(vast_start_takes_the_next_offer_three_times)
{
    Bench b;
    b.vast.asks[10].taken = b.vast.asks[11].taken = true;
    VastStarted s = b.Go();
    CHECK(!s.error && s.offer.id == 12 && b.vast.Count("PUT") == 3 && b.journal.entries.size() == 1);
    Bench c;
    for (auto& a : c.vast.asks) a.second.taken = true;
    s = c.Go();
    CHECK(s.error.kind == Kind::Taken && s.error.text.find("not available") != std::string::npos && !s.rental && c.vast.Count("PUT") == 3 && c.journal.entries.empty());

    // The other answer that vast.ai documents for it.
    struct Late : FakeVast
    {
        using FakeVast::FakeVast;
        VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& c) override
        {
            VastReply r = FakeVast::Call(method, path, body, c);
            if (r.status == 404) r = Answer(410, R"({"success":false,"error":"no_such_ask","msg":"error 410/3907: no_such_ask Instance type 10 is no longer available."})");
            return r;
        }
    };
    Bench d;
    Late v(d.clock);
    v.asks = d.vast.asks;
    v.asks[10].taken = true;
    VastClient client(v, d.clock, d.journal);
    s = client.Start(d.start, d.cancel);
    CHECK(!s.error && s.offer.id == 11 && v.Count("PUT") == 2);
}

TEST(vast_start_reads_the_ignored_list_before_every_request)
{
    TempFolder t;
    Bench b;
    b.start.limits.ignoredFile = t.Write("list.txt", "100"); // added since the search
    b.vast.asks[11].taken = true;
    b.vast.before = [&](std::string const& method, auto const&) {
        if (method == "PUT") t.Write("list.txt", "100, 102");
    };
    VastStarted s = b.Go();
    CHECK(!s.error && s.offer.machine == 103 && b.vast.Count("PUT") == 2);

    // It becomes unreadable while "too many requests" is waited out.
    Bench c;
    c.start.limits.ignoredFile = t.path / "list.txt";
    c.vast.fault = [&](std::string const& method, auto const&) {
        if (method == "PUT") fs::remove(t.path / "list.txt");
        return Fault::TooMany;
    };
    s = c.Go();
    CHECK(s.error.kind == Kind::IgnoredList && !s.rental && c.vast.Count("PUT") == 1 && c.journal.entries.empty());
}

TEST(vast_start_never_rents_again_after_an_unclear_answer)
{
    for (Fault f : {Fault::LostAfter, Fault::ErrorAfter, Fault::Garbage, Fault::Cut})
    {
        Bench b; // it was rented: found by its label, also when it shows up late
        b.vast.showDelay = 40000;
        b.vast.fault = [&](std::string const& method, auto const&) { return method == "PUT" ? f : Fault::None; };
        VastStarted const s = b.Go();
        CHECK(!s.error && s.rental && s.rental->Id() == 1000 && b.vast.Count("PUT") == 1);
    }
    for (Fault f : {Fault::LostBefore, Fault::ErrorBefore})
    {
        Bench b; // it was not: the entry stays, until an hour of complete lists has passed
        b.vast.fault = [&](std::string const& method, auto const&) { return method == "PUT" ? f : Fault::None; };
        VastStarted const s = b.Go();
        CHECK(s.error.kind == Kind::Unclear && s.rental && s.rental->Id() == 0 && b.vast.Count("PUT") == 1 && b.journal.entries.size() == 1);
        CHECK(b.vast.Count("GET") >= 5 && b.clock.ms >= 90000);
        CHECK(b.Go().error.kind == Kind::OpenRental && b.vast.Count("PUT") == 1);
        CHECK(b.client.Destroy(*s.rental, 60000).outcome == Outcome::NotConfirmed && b.journal.entries.size() == 1);
        VastLeftovers l = b.client.FindLeftovers(b.cancel);
        CHECK(!l.error && l.running.empty() && l.possible.size() == 1);
        b.clock.ms += 3000 * 1000;
        l = b.client.FindLeftovers(b.cancel);
        CHECK(l.possible.size() == 1);
        b.clock.ms += 700 * 1000;
        b.vast.fault = [&](auto const&, auto const&) { return Fault::Cut; };
        l = b.client.FindLeftovers(b.cancel);
        CHECK(l.error && l.possible.size() == 1); // no complete list: not closed
        b.vast.fault = nullptr;
        l = b.client.FindLeftovers(b.cancel);
        CHECK(!l.error && l.possible.empty() && b.journal.entries.empty());
    }
    // Success without an ID.
    struct NoId : FakeVast
    {
        using FakeVast::FakeVast;
        VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& c) override
        {
            VastReply r = FakeVast::Call(method, path, body, c);
            if (std::string(method) == "PUT") r.body = R"({"success":true,"new_contract":null})";
            return r;
        }
    };
    Bench b;
    NoId v(b.clock);
    v.asks = b.vast.asks;
    VastClient client(v, b.clock, b.journal);
    VastStarted const s = client.Start(b.start, b.cancel);
    CHECK(!s.error && s.rental->Id() == 1000 && v.Count("PUT") == 1);
}

TEST(vast_start_reports_refusals)
{
    struct Refusing : FakeVast
    {
        using FakeVast::FakeVast;
        VastReply refusal;
        VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& c) override
        {
            VastReply r = FakeVast::Call(method, path, std::string(method) == "PUT" ? "{\"label\":\"x\"}" : body, c);
            return std::string(method) == "PUT" ? refusal : r;
        }
    };
    struct
    {
        int status;
        char const* body;
        Kind kind;
    } const cases[] = {{401, "{\"msg\":\"bad key\"}", Kind::KeyRejected},
                       {403, "", Kind::KeyRejected},
                       {400, R"({"success":false,"error":"insufficient_credit","msg":"Your account lacks Credit"})", Kind::NoCredit},
                       {402, R"({"detail":"pay"})", Kind::NoCredit},
                       {400, R"({"success":false,"error":"bad_request","msg":"disk"})", Kind::Rejected},
                       {404, R"({"success":false,"error":"no_such_user"})", Kind::Rejected}};
    for (auto const& c : cases)
    {
        Bench b;
        Refusing v(b.clock); // it has no offers, so nothing is ever rented
        v.refusal = {State::Answered, c.status, c.body, {}};
        VastClient client(v, b.clock, b.journal);
        VastStarted const s = client.Start(b.start, b.cancel);
        CHECK(s.error.kind == c.kind && s.error.status == c.status && !s.rental && v.Count("PUT") == 1 && b.journal.entries.empty());
    }
    // Refusals that could be from something in between: unclear.
    for (auto const& [status, body] : std::vector<std::pair<int, char const*>>{{408, "{\"msg\":\"timeout\"}"}, {404, "<html>"}, {302, ""}, {200, "{\"success\":false}"}})
    {
        Bench b;
        Refusing v(b.clock);
        v.refusal = {State::Answered, status, body, {}};
        VastClient client(v, b.clock, b.journal);
        VastStarted const s = client.Start(b.start, b.cancel);
        CHECK(s.error.kind == Kind::Unclear && s.rental && v.Count("PUT") == 1 && b.journal.entries.size() == 1);
    }
    {
        Bench b; // too many requests, for good
        Refusing v(b.clock);
        v.refusal = {State::Answered, 429, "<html>", {}};
        VastClient client(v, b.clock, b.journal);
        VastStarted const s = client.Start(b.start, b.cancel);
        CHECK(s.error.kind == Kind::Busy && !s.rental && v.Count("PUT") == 5 && b.journal.entries.empty());
    }
    Bench b;
    b.vast.fault = [](std::string const& method, auto const&) { return method == "PUT" ? Fault::NotSent : Fault::None; };
    VastStarted const s = b.Go();
    CHECK(s.error.kind == Kind::Network && s.error.text == "no route" && !s.rental && b.vast.Count("PUT") == 1 && b.journal.entries.empty());
    Bench c;
    int puts = 0;
    c.vast.fault = [&](std::string const& method, auto const&) { return method == "PUT" && ++puts < 3 ? Fault::TooMany : Fault::None; };
    CHECK(!c.Go().error && puts == 3 && c.vast.Ours() == 1);
}

TEST(vast_cancel_at_any_call_leaves_nothing)
{
    int cancelled = 0;
    for (int64_t late : {0, 20000})
        for (int at = 0; at < 60; ++at)
        {
            Bench b;
            b.vast.showDelay = late;
            b.vast.cancel = &b.cancel;
            b.vast.cancelAt = at;
            VastStarted const s = b.Go();
            if (!b.cancel)
            {
                CHECK(!s.error);
                continue;
            }
            ++cancelled;
            CHECK(s.error.kind == Kind::Cancelled && b.vast.Ours() == 0 && b.Accounted() && b.vast.Count("PUT") <= 1);
            CHECK(!s.rental || s.rental->Id() == 0);
        }
    CHECK(cancelled > 20);
    Bench b;
    b.cancel = true;
    CHECK(b.Go().error.kind == Kind::Cancelled && b.vast.calls.empty() && b.journal.entries.empty());
}

TEST(vast_start_checks_what_it_got)
{
    struct
    {
        std::function<void(Machine&)> change;
        Kind kind;
    } const cases[] = {{[](Machine& m) { m.price = 0.21; }, Kind::PriceChanged}, {[](Machine& m) { m.machine = 555; }, Kind::WrongMachine}};
    for (auto const& c : cases)
    {
        Bench b;
        b.vast.rented = c.change;
        VastStarted const s = b.Go();
        CHECK(s.error.kind == c.kind && !s.rental && b.vast.Ours() == 0 && b.vast.Count("PUT") == 1 && b.journal.entries.empty());
    }
    Bench b; // a rounding difference
    b.vast.rented = [](Machine& m) { m.price = 0.2004; };
    CHECK(!b.Go().error);
    for (double const price : {0.0, -0.1, 0.05, 0.15}) // the limits on cost count with it: never less than was offered
    {
        Bench p;
        p.vast.rented = [&](Machine& m) { m.price = price; };
        VastStarted const s = p.Go();
        CHECK(!s.error && s.offer.perHour == std::max(p.start.candidates[0].perHour, price));
    }

    // The ID in the answer is another machine: it is left alone, and the label stays noted.
    Bench c;
    c.vast.rented = [](Machine& m) { m.label = "other"; };
    VastStarted s = c.Go();
    CHECK(s.error.kind == Kind::WrongMachine && s.rental && s.rental->Id() == 0 && c.vast.Count("DELETE") == 0 && c.journal.entries.size() == 1);

    // Without any label, on the machine that was rented: it is ours.
    Bench d;
    d.vast.rented = [](Machine& m) { m.labelNull = true; };
    s = d.Go();
    CHECK(s.error.kind == Kind::StartTimeout && !s.rental && d.vast.Ours() == 0 && d.journal.entries.empty());

    // Without any label, on another machine: it is not touched, and stays noted with its ID.
    Bench e;
    e.vast.rented = [](Machine& m) { m.labelNull = true, m.machine = 555; };
    s = e.Go();
    CHECK(s.error.kind == Kind::StartTimeout && s.rental && s.rental->Id() == 1000 && e.vast.Count("DELETE") == 0 && e.Accounted());
    CHECK(e.journal.entries.begin()->second.id == 1000);
}

TEST(vast_start_tries_one_other_machine)
{
    struct
    {
        std::function<void(Machine&)> change;
        Kind kind;
    } const cases[] = {{[](Machine& m) { m.runsAt = INT64_MAX; }, Kind::StartTimeout},
                       {[](Machine& m) { m.status = "exited"; }, Kind::StartFailed},
                       {[](Machine& m) { m.status = "offline"; }, Kind::StartFailed},
                       {[](Machine& m) { m.runsAt = INT64_MAX, m.message = "Error response from daemon"; }, Kind::StartFailed},
                       {[](Machine& m) { m.goneAt = m.runsAt - 30000; }, Kind::StartFailed}};
    for (auto const& c : cases)
    {
        Bench b;
        b.start.candidates[1].machine = b.vast.asks[11].machine = 100; // another offer on the same machine
        int n = 0;
        b.vast.rented = [&](Machine& m) {
            if (n++ == 0) c.change(m);
        };
        VastStarted s = b.Go();
        CHECK(!s.error && s.offer.id == 12 && b.vast.Ours() == 1 && b.vast.maxOurs == 1 && b.Accounted());

        Bench d;
        d.vast.rented = c.change;
        s = d.Go();
        CHECK(s.error.kind == c.kind && !s.rental && d.vast.Count("PUT") == 2 && d.vast.Ours() == 0 && d.journal.entries.empty());
    }
    // No second machine while the first may still run.
    Bench b;
    b.vast.rented = [](Machine& m) { m.status = "exited"; };
    b.vast.fault = [](std::string const& method, auto const&) { return method == "DELETE" ? Fault::ErrorBefore : Fault::None; };
    VastStarted const s = b.Go();
    CHECK(s.error.kind == Kind::StartFailed && s.rental && s.rental->Id() == 1000 && b.vast.Count("PUT") == 1 && b.Accounted());
}

// One odd answer does not cost a good machine; two in a row are believed.
TEST(vast_start_needs_two_looks_to_miss_a_machine)
{
    struct Odd : FakeVast
    {
        using FakeVast::FakeVast;
        std::function<char(int look)> how; // of the nth look at the machine: 'g' or '4' gone, 'e' an error, ' ' as it is
        int looks = 0;
        VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& c) override
        {
            VastReply r = FakeVast::Call(method, path, body, c);
            if (std::string(method) != "GET" || path.find("/instances/1000/") == std::string::npos || Count("DELETE") > 0) return r;
            char const what = how(++looks);
            if (what == 'g') return Answer(200, "{\"instances\":null}");
            if (what == '4') return Answer(404, R"({"success":false,"error":"no_such_instance"})");
            if (what == 'e') return Answer(503, "<html>busy</html>");
            return r;
        }
    };
    struct
    {
        char const* looks; // then all as it is
        bool starts;
    } const cases[] = {{" g", true}, {" 4", true}, {" g g g g", true}, {" geg", true}, {"g ", true}, {"ggggg ", true}, {" gg", false}, {" 44", false}, {" g4", false},
                       {"ggg gg", false}};
    for (auto const& c : cases)
    {
        Bench b;
        Odd v(b.clock);
        v.asks = b.vast.asks;
        v.runDelay = 60000;
        std::string const looks = c.looks;
        v.how = [&](int look) { return static_cast<size_t>(look) <= looks.size() ? looks[static_cast<size_t>(look) - 1] : ' '; };
        b.start.machines = 1;
        VastStarted const s = VastClient(v, b.clock, b.journal).Start(b.start, b.cancel);
        bool const good = c.starts ? !s.error && s.rental && s.rental->Id() == 1000 && v.Ours() == 1 && v.Count("DELETE") == 0
                                   : s.error.kind == Kind::StartFailed && s.error.text == "the machine is gone" && !s.rental && v.Ours() == 0 && b.stored.empty();
        if (!good) std::printf("  '%s'\n", c.looks);
        CHECK(good);
    }
    // One that never shows is waited for a minute, as before.
    Bench b;
    Odd v(b.clock);
    v.asks = b.vast.asks;
    v.how = [](int) { return 'g'; };
    b.start.machines = 1;
    int64_t const begin = b.clock.ms;
    CHECK(VastClient(v, b.clock, b.journal).Start(b.start, b.cancel).error.kind == Kind::StartFailed && b.clock.ms - begin >= 60000);
}

TEST(vast_ssh_addresses_are_checked)
{
    struct Odd : FakeVast
    {
        using FakeVast::FakeVast;
        std::string from, to;
        VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& c) override
        {
            VastReply r = FakeVast::Call(method, path, body, c);
            if (size_t const at = r.body.find(from); at != std::string::npos) r.body.replace(at, from.size(), to);
            return r;
        }
    };
    struct
    {
        char const *from, *to;
        bool direct;
    } const cases[] = {{"203.0.113.7", "-oProxyCommand=x", false}, {"203.0.113.7", "a b", false}, {"203.0.113.7", "a;b", false}, {"\"40022\"", "\"70000\"", false},
                       {"\"40022\"", "\"22 -o\"", false}, {"\"40022\"", "40022", false}, {"203.0.113.7", "2001:db8::7", true}, {"ssh5.vast.ai", "$(x)", true}};
    for (auto const& c : cases)
    {
        Bench b;
        Odd v(b.clock);
        v.asks = b.vast.asks;
        v.from = c.from;
        v.to = c.to;
        VastClient client(v, b.clock, b.journal);
        VastStarted const s = client.Start(b.start, b.cancel);
        CHECK(!s.error && !s.ssh.empty() && (s.ssh[0].port == 40022) == c.direct && s.direct == c.direct);
        for (VastSsh const& a : s.ssh) CHECK(a.host.find_first_of(" ;$\n") == std::string::npos && a.host[0] != '-' && a.port > 0 && a.port < 65536);
    }
}

TEST(vast_destroy_is_confirmed)
{
    // Only "no such instance" counts as gone, and it may take a while.
    for (Fault f : {Fault::LostBefore, Fault::ErrorBefore, Fault::Garbage, Fault::Cut, Fault::NotSent, Fault::TooMany})
    {
        Bench b;
        VastStarted const s = b.Go();
        b.vast.goneDelay = 20000;
        b.vast.fault = [&](std::string const& method, auto const&) { return method == "GET" ? f : Fault::None; };
        VastDestroyed d = b.client.Destroy(*s.rental, 120000);
        CHECK(d.outcome == Outcome::NotConfirmed && d.last && b.vast.Ours() == 0); // our own request's ID: destroyed blind
        CHECK(b.journal.entries.size() == 1);
        b.vast.fault = nullptr;
        d = b.client.Destroy(*s.rental, 120000);
        CHECK(d.outcome == Outcome::Destroyed && b.journal.entries.empty());
    }
    Bench b;
    VastStarted const s = b.Go();
    int64_t const until = b.clock.ms + 90000;
    b.vast.fault = [&](std::string const& method, auto const&) { return method == "DELETE" && b.clock.ms < until ? Fault::LostBefore : Fault::None; };
    b.vast.goneDelay = 25000;
    CHECK(b.client.Destroy(*s.rental, 10 * 60000).outcome == Outcome::Destroyed && b.vast.Ours() == 0);

    // The caller may give up; the journal does not.
    Bench c;
    VastStarted const t = c.Go();
    std::atomic<bool> abandon{true};
    CHECK(c.client.Destroy(*t.rental, 60000, &abandon).outcome == Outcome::NotConfirmed && c.vast.Ours() == 1 && c.journal.entries.size() == 1);

    // A machine that turns up later under the label of an unclear request, and a second one with the same label.
    Bench f;
    f.vast.fault = [](std::string const& method, auto const&) { return method == "PUT" ? Fault::LostAfter : Fault::None; };
    f.vast.showDelay = 10 * 60000;
    VastStarted const w = f.Go();
    CHECK(w.error.kind == Kind::Unclear && w.rental && w.rental->Id() == 0 && f.vast.Ours() == 1);
    if (!w.rental) return;
    f.clock.ms += 10 * 60000;
    f.vast.machines[1001] = f.vast.machines[1000];
    CHECK(f.client.Destroy(*w.rental, 120000).outcome == Outcome::Destroyed && f.vast.Ours() == 0 && f.Accounted() && f.journal.entries.empty());

    // A leftover whose label cannot be read is not destroyed blind.
    Bench d;
    d.Go();
    VastLeftovers const l = d.client.FindLeftovers(d.cancel);
    d.vast.fault = [&](std::string const& method, auto const&) { return method == "GET" ? Fault::ErrorBefore : Fault::None; };
    CHECK(l.running.size() == 1 && d.client.Destroy(l.running[0], 60000).outcome == Outcome::NotConfirmed && d.vast.Count("DELETE") == 0 && d.vast.Ours() == 1);

    // The ID has become someone else's.
    Bench e;
    VastStarted const u = e.Go();
    e.vast.machines[1000].label = "other";
    CHECK(e.client.Destroy(*u.rental, 60000).outcome == Outcome::NotOurs && e.vast.Count("DELETE") == 0 && e.vast.machines.count(1000) == 1);
}

TEST(vast_leftovers_are_read_whole)
{
    Bench b;
    std::string const ours = b.journal.NewLabel(), far = "srup-ffffffffffffffff-0000000000000001";
    for (int i = 0; i < 60; ++i) b.vast.machines[600 + i] = {"other", false, 900, 0.1};
    b.vast.machines[700] = {ours, false, 901, 0.1};
    b.vast.machines[701] = {far, false, 902, 0.1};
    b.vast.machines[702] = {"", true, 903, 0.1};
    VastLeftovers l = b.client.FindLeftovers(b.cancel);
    CHECK(!l.error && l.running.size() == 1 && l.running[0].Id() == 700 && l.running[0].Label() == ours && b.vast.calls.size() == 3);
    CHECK(l.elsewhere.size() == 1 && l.elsewhere[0].id == 701 && l.elsewhere[0].label == far && l.possible.empty());

    // The last page fails: an error, never "none".
    int n = 0;
    for (Fault f : {Fault::Cut, Fault::LostBefore, Fault::ErrorBefore})
    {
        n = 0;
        b.vast.fault = [&](auto const&, auto const&) { return ++n == 3 ? f : Fault::None; };
        l = b.client.FindLeftovers(b.cancel);
        CHECK(l.error && l.running.empty());
    }
    b.vast.fault = nullptr;
    CHECK(b.client.Destroy(b.client.FindLeftovers(b.cancel).running.at(0), 60000).outcome == Outcome::Destroyed);
    CHECK(b.vast.machines.count(700) == 0 && b.vast.machines.count(701) == 1 && b.vast.foreignDeletes == 0);

    // A list that goes round in circles, never ends, or has an entry that cannot be read.
    struct Odd : FakeVast
    {
        using FakeVast::FakeVast;
        int mode = 0, n = 0;
        VastReply Call(char const*, std::string const&, std::string const&, VastStop const&) override
        {
            clock.ms += 100;
            ++n;
            if (mode == 0) return Answer(200, R"({"success":true,"instances":[],"next_token":"a/b=="})");
            if (mode == 1) return Answer(200, "{\"success\":true,\"instances\":[],\"next_token\":\"" + std::to_string(n) + "\"}");
            if (mode == 2) return Answer(200, R"({"success":true,"instances":[{"id":5}],"next_token":null})");
            if (mode == 3) return Answer(200, R"({"success":true,"instances":[]})");
            if (mode == 4) return Answer(200, R"({"success":false,"instances":[],"next_token":null})");
            return Answer(200, R"({"success":true,"instances":null,"next_token":null})");
        }
    };
    for (int mode = 0; mode < 6; ++mode)
    {
        Odd v(b.clock);
        v.mode = mode;
        CHECK(VastClient(v, b.clock, b.journal).FindLeftovers(b.cancel).error.kind == Kind::BadReply && v.n <= (mode == 1 ? 200 : 2));
    }
}

TEST(vast_leftovers_close_what_is_gone)
{
    Bench b;
    VastStarted const s = b.Go();
    std::string const label = s.rental->Label();
    b.vast.machines.erase(1000); // its watchdog destroyed it
    b.clock.ms += 120000;
    b.vast.fault = [](auto const&, std::string const& path) { return path.find("/v0/") != std::string::npos ? Fault::ErrorBefore : Fault::None; };
    VastLeftovers l = b.client.FindLeftovers(b.cancel);
    CHECK(l.error && l.possible.size() == 1 && b.journal.entries.size() == 1);
    b.vast.fault = nullptr;
    l = b.client.FindLeftovers(b.cancel);
    CHECK(!l.error && l.running.empty() && l.possible.empty() && b.journal.entries.empty());

    // Its ID belongs to another machine now: only the label is looked for.
    b.vast.machines[1000] = {"other", false, 1, 0.1};
    b.journal.entries[label] = {label, 1, 1, 0.1, b.clock.UnixSeconds() - 5000, 1000, 0};
    l = b.client.FindLeftovers(b.cancel);
    CHECK(!l.error && l.running.empty() && l.possible.size() == 1 && l.possible[0].Id() == 0);
    // A possible one that is found after all.
    b.vast.machines[1001] = {label, false, 1, 0.1};
    l = b.client.FindLeftovers(b.cancel);
    CHECK(l.running.size() == 1 && l.running[0].Id() == 1001 && l.possible.empty() && b.journal.entries[label].id == 1001);
    CHECK(b.vast.foreignDeletes == 0);
}

// ---- a machine that shows up late -----------------------------------------------------------------------------------

TEST(vast_late_machine_is_never_forgotten)
{
    // Each of these made the first "no such instance" count, and the machine ran on without anyone knowing.
    std::function<void(Bench&)> const cases[] = {
        [](Bench& b) { // four times "too many requests" before the machine is rented
            b.vast.fault = [&, n = 0](std::string const& method, auto const&) mutable { return method == "PUT" && ++n < 5 ? Fault::TooMany : Fault::None; };
        },
        [](Bench& b) { // the answer to the request takes 61 s
            b.vast.after = [&](std::string const& method) {
                if (method == "PUT") b.clock.ms += 61000;
            };
        },
        [](Bench& b) { // the PC's clock is put forward
            b.vast.after = [&](std::string const& method) {
                if (method == "PUT") b.clock.wall += 86400;
            };
        }};
    for (auto const& change : cases)
    {
        Bench b;
        change(b);
        b.vast.showDelay = 30000;
        b.vast.after = [&, inner = b.vast.after](std::string const& method) { // cancelled as soon as it is rented
            if (inner) inner(method);
            if (method == "PUT" && !b.vast.machines.empty() && b.vast.nextId > 1000) b.cancel = true;
        };
        VastStarted const s = b.Go();
        CHECK(s.error.kind == Kind::Cancelled && b.vast.Count("DELETE") > 0 && b.vast.Ours() == 0 && b.Accounted());
    }

    // It shows up after 90 s: no second machine while it may still come.
    Bench b;
    b.vast.showDelay = 90000;
    b.Go();
    b.clock.ms += 600000;
    CHECK(b.vast.Count("PUT") == 1 && b.vast.second == 0 && b.vast.maxOurs == 1 && b.Accounted());
}

TEST(vast_late_machine_survives_a_restart)
{
    Bench b;
    std::string const label = b.journal.NewLabel();
    // The application ended right after the answer, and starts again two minutes later.
    b.vast.machines[1000] = {label, false, 100, 0.1, b.clock.ms + 180000, b.clock.ms + 200000};
    b.journal.entries[label] = {label, 10, 100, 0.2, b.clock.UnixSeconds() - 120, 1000};
    VastLeftovers const l = b.client.FindLeftovers(b.cancel);
    CHECK(!l.error && l.running.empty() && l.possible.size() == 1 && b.Accounted());
    CHECK(b.Go().error.kind == Kind::OpenRental);
}

TEST(vast_two_copies_rent_one_machine)
{
    // The second copy starts a run just when the first one has put its first machine away and takes another.
    struct Hooked : VastJournal
    {
        using VastJournal::VastJournal;
        std::function<void()> closed;
        bool Close(std::string const& label) override
        {
            bool const ok = VastJournal::Close(label);
            if (auto const run = std::exchange(closed, nullptr)) run();
            return ok;
        }
    };
    TempFolder t;
    Bench b;
    Hooked first(t.path);
    VastJournal second(t.path);
    VastClient one(b.vast, b.clock, first), two(b.vast, b.clock, second);
    VastStarted other;
    first.closed = [&] { other = two.Start(b.start, b.cancel); };
    b.vast.asks[10].taken = true;
    CHECK(!one.Start(b.start, b.cancel).error);
    CHECK(other.error.kind == Kind::InUse && b.vast.second == 0 && b.vast.Ours() == 1);
}

TEST(vast_leftover_without_an_entry_is_noted)
{
    Bench b;
    std::string const label = b.journal.NewLabel();
    b.vast.machines[1000] = {label, false, 100, 0.1};
    VastLeftovers const l = b.client.FindLeftovers(b.cancel);
    CHECK(!l.error && l.running.size() == 1 && b.journal.entries.count(label) == 1);
    CHECK(b.Go().error.kind == Kind::OpenRental && b.vast.second == 0);
}

TEST(vast_unseen_machine_is_gone_only_by_the_rules)
{
    // DELETE does not know it yet: ten minutes must pass, however often it is asked for, and the wall clock does not count.
    Bench b;
    b.vast.showDelay = 8 * 60000;
    b.vast.lateRefused = true;
    b.vast.after = [&](std::string const& method) {
        if (method == "PUT") b.cancel = true;
    };
    VastStarted const s = b.Go();
    CHECK(s.error.kind == Kind::Cancelled && s.rental && s.rental->Id() == 1000 && b.vast.Count("DELETE") >= 5 && b.Accounted());
    if (!s.rental) return;
    b.cancel = false;
    b.clock.wall += 86400;
    CHECK(b.client.Destroy(*s.rental, 30000).outcome == Outcome::NotConfirmed);
    CHECK(b.client.FindLeftovers(b.cancel).possible.size() == 1 && b.Accounted());
    VastDestroyed const d = b.client.Destroy(*s.rental, 10 * 60000); // by now it shows up
    CHECK(d.outcome == Outcome::Destroyed && !d.byTime && b.vast.Ours() == 0 && b.stored.empty());

    // One that never shows up: closed by time, and no other machine is tried for it.
    Bench c;
    c.vast.showDelay = INT64_MAX / 2;
    c.vast.lateRefused = true;
    c.vast.runDelay = 0;
    c.vast.fault = [&](std::string const& method, auto const&) { return method == "PUT" ? Fault::None : c.clock.ms < 590000 ? Fault::LostBefore : Fault::None; };
    VastStarted const n = c.Go();
    CHECK(n.error && !n.rental && c.vast.Count("PUT") == 1 && c.stored.empty() && n.earlier.size() == 1);

    // Accepted, but it turns up all the same: found by its label.
    Bench e;
    e.vast.showDelay = 90000;
    e.start.machines = 1;
    VastStarted const u = e.Go();
    CHECK(u.error.kind == Kind::StartFailed && !u.rental && e.vast.Ours() == 0);
    std::string const label = e.journal.NewLabel();
    e.vast.machines[1000] = {label, false, 100, 0.1};
    CHECK(e.client.FindLeftovers(e.cancel).running.size() == 1 && e.stored.count(label) == 1);

    // After a restart the entry says that a DELETE was accepted: two complete looks without it are enough.
    Bench f;
    f.stored[label] = {label, 10, 100, 0.1, f.clock.UnixSeconds(), 1000, f.clock.UnixSeconds(), false, true};
    CHECK(f.client.FindLeftovers(f.cancel).possible.size() == 1 && f.client.FindLeftovers(f.cancel).possible.empty() && f.stored.empty());
    // Without that, ten minutes of this process.
    f.stored[label] = {label, 10, 100, 0.1, f.clock.UnixSeconds() - 9000, 1000, f.clock.UnixSeconds() - 9000};
    MemoryJournal journal(f.stored);
    VastClient client(f.vast, f.clock, journal);
    for (int i = 0; i < 4; ++i) CHECK(client.FindLeftovers(f.cancel).possible.size() == 1);
    // And even then not before it was asked to be destroyed.
    f.clock.ms += 600000;
    VastLeftovers const l = client.FindLeftovers(f.cancel);
    CHECK(l.possible.size() == 1 && f.stored.size() == 1);
    VastDestroyed const g = client.Destroy(l.possible.at(0), 60000);
    CHECK(g.outcome == Outcome::Destroyed && g.byTime && f.vast.Count("DELETE") >= 1 && f.stored.empty());

    // Nothing can be read until long after the time has passed, and the machine is later still.
    Bench h;
    h.vast.showDelay = 3600000;
    h.vast.fault = [&](std::string const& method, auto const&) { return method == "PUT" || h.clock.ms > 700000 ? Fault::None : Fault::ErrorBefore; };
    h.Go();
    CHECK(h.vast.Count("DELETE") >= 1 && h.vast.Ours() == 0);
}

TEST(vast_another_label_is_remembered)
{
    // The label is another one once, and then nothing can be read: not even the ID from our own request is destroyed.
    Bench b;
    bool shown = false;
    std::optional<VastRental> copy;
    b.vast.rented = [](Machine& m) { m.label = "other"; };
    b.vast.fault = [&](std::string const& method, std::string const& path) {
        if (method != "GET" || !path.starts_with("/api/v0/instances/")) return Fault::None;
        return std::exchange(shown, true) ? Fault::ErrorBefore : Fault::None;
    };
    b.start.events = [&](VastEvent const& e) {
        if (e.kind == VastEvent::Kind::Rented) copy = *e.rental;
    };
    VastStarted const s = b.Go();
    CHECK(shown && s.error.kind == Kind::WrongMachine && s.rental && s.rental->Id() == 0 && b.stored.size() == 1);
    // A copy from before that does not bring the ID back.
    CHECK(copy && copy->Id() == 1000 && b.client.Destroy(*copy, 60000).outcome == Outcome::NotOurs);
    CHECK(b.vast.Count("DELETE") == 0 && b.stored.size() == 1 && b.stored.begin()->second.id == 0);

    // The same when Check has read it.
    Bench c;
    VastStarted const t = c.Go();
    c.vast.machines[1000].label = "other";
    CHECK(c.client.Check(*t.rental, c.cancel).error.kind == Kind::WrongMachine);
    c.vast.fault = [](std::string const&, std::string const& path) { return path.starts_with("/api/v0/instances/") ? Fault::ErrorBefore : Fault::None; };
    CHECK(c.client.Destroy(*t.rental, 60000).outcome == Outcome::NotOurs && c.vast.Count("DELETE") == 0);
}

TEST(vast_old_copy_does_not_bring_an_entry_back)
{
    Bench b;
    std::optional<VastRental> copy;
    b.start.events = [&](VastEvent const& e) {
        if (e.kind == VastEvent::Kind::Rented) copy = *e.rental;
    };
    VastStarted const s = b.Go();
    CHECK(b.client.Destroy(*s.rental, 60000).outcome == Outcome::Destroyed && b.stored.empty());
    CHECK(b.client.Check(*copy, b.cancel).state == VastCheck::State::Gone);
    CHECK(b.client.Destroy(*copy, 60000).outcome == Outcome::Destroyed && b.stored.empty());
}

TEST(vast_machine_back_after_all_is_noted_again)
{
    Bench b;
    VastStarted const s = b.Go();
    Machine const m = b.vast.machines[1000];
    CHECK(b.client.Destroy(*s.rental, 60000).outcome == Outcome::Destroyed && b.stored.empty());
    b.vast.machines[1000] = m;
    b.vast.fault = [](std::string const& method, auto const&) { return method == "DELETE" ? Fault::ErrorBefore : Fault::None; };
    CHECK(b.client.Destroy(*s.rental, 30000).outcome == Outcome::NotConfirmed && b.stored.size() == 1 && b.Accounted());
}

TEST(vast_old_copy_without_an_id_is_gone)
{
    Bench b;
    b.vast.fault = [](std::string const& method, auto const&) { return method == "PUT" ? Fault::LostBefore : Fault::None; };
    VastStarted const s = b.Go();
    CHECK(s.rental && s.rental->Id() == 0 && b.stored.size() == 1);
    VastEntry const entry = b.stored.begin()->second;
    CHECK(b.client.Destroy(*s.rental, 60000).outcome == Outcome::NotConfirmed && b.stored.size() == 1); // not closed yet
    for (int i = 0; i < 4; ++i)
    {
        b.clock.ms += 3600000;
        b.client.FindLeftovers(b.cancel);
    }
    CHECK(b.stored.empty());

    // Only a complete list says so.
    b.vast.fault = [](auto const&, auto const&) { return Fault::ErrorBefore; };
    CHECK(b.client.Destroy(*s.rental, 60000).outcome == Outcome::NotConfirmed && b.stored.empty());
    b.vast.fault = nullptr;
    size_t const calls = b.vast.calls.size();
    CHECK(b.client.Destroy(*s.rental, 60000).outcome == Outcome::Destroyed && b.stored.empty());
    CHECK(b.vast.calls.size() == calls + 1 && b.vast.Count("DELETE") == 0);

    // With an entry again it is not closed.
    b.stored[entry.label] = entry;
    CHECK(b.client.Destroy(*s.rental, 60000).outcome == Outcome::NotConfirmed && b.stored.size() == 1);
    b.stored.clear();

    // A machine with the label is destroyed all the same.
    b.vast.machines[1000] = {entry.label, false, 100, 0.1};
    CHECK(b.client.Destroy(*s.rental, 60000).outcome == Outcome::Destroyed && b.vast.Ours() == 0 && b.stored.empty() && b.Accounted());
}

TEST(vast_old_copy_with_another_label_stays_closed)
{
    Bench b;
    VastStarted const s = b.Go();
    CHECK(b.client.Destroy(*s.rental, 60000).outcome == Outcome::Destroyed && b.stored.empty());
    b.vast.machines[1000] = {"other", false, 100, 0.1};
    int const deletes = b.vast.Count("DELETE");
    CHECK(b.client.Check(*s.rental, b.cancel).error.kind == Kind::WrongMachine && b.stored.empty());
    CHECK(b.client.Destroy(*s.rental, 60000).outcome == Outcome::Destroyed && b.stored.empty());
    CHECK(b.vast.Count("DELETE") == deletes && b.vast.foreignDeletes == 0 && b.vast.machines.count(1000) == 1);

    // With an entry again, the other label is noted in it.
    VastEntry e;
    e.label = s.rental->Label();
    e.id = 1000;
    e.seen = true;
    b.stored[e.label] = e;
    CHECK(b.client.Check(*s.rental, b.cancel).error.kind == Kind::WrongMachine);
    CHECK(b.stored.size() == 1 && b.stored.begin()->second.foreign && b.stored.begin()->second.id == 0);
}

TEST(vast_only_an_error_report_counts_as_failing)
{
    // The message stays for longer than three looks, and then the machine runs.
    auto const fails = [](std::string const& message) {
        Bench b;
        b.start.machines = 1;
        b.vast.rented = [&](Machine& m) { m.message = message; };
        VastStarted const s = b.Go();
        CHECK(s.error ? s.error.kind == Kind::StartFailed && !s.rental && b.vast.Ours() == 0 : s.rental && b.vast.Ours() == 1);
        return static_cast<bool>(s.error);
    };
    for (char const* good :
         {"#7 11.65 Get:45 http://archive.ubuntu.com/ubuntu noble/main amd64 libglib2.0-0", "#7 22.21 Setting up perl-base (5.38.2) ...",
          "#7 11.70 Get:46 http://archive.ubuntu.com/ubuntu noble/main amd64 libgpg-error0 amd64 1.47", "#7 22.30 Setting up libgpg-error0:amd64 (1.47) ...",
          "Unpacking liberror-perl (0.17029-2) ...", "7b1bda5b9b14: Verifying Checksum", "ghcr.io/speedyrulz/srup-worker: Pulling from x",
          "Successfully loaded ghcr.io/speedyrulz/srup-worker", "#7 12.00 libgpg-error0 libxcb-errors0", "#7 12.00 error-pages", "Errors: 0", "error", "#7", "#",
          "#7 12.00 Err:5 http://archive.ubuntu.com/ubuntu noble InRelease", "#7 30.10 Failed to connect to bus: No such file or directory",
          "#7 9.00 ERROR: a warning of pip\\n#7 9.10 Installing", "\\n \\r\\n"})
        CHECK(!fails(good));
    for (char const* bad :
         {"Error response from daemon: no such image", "docker: Error response from daemon: x", "Error: x", "ERROR: failed to solve: x", "error: x", "error x",
          "#7 ERROR: process x did not complete", "#7 11.65 error: x", "failed to solve: x", "#7 11.65 failed to fetch x",
          "#7 1.00 Get:1 x\\n#7 2.00 Error: x\\n", "Pulling\\r\\n  Error: x"})
        CHECK(fails(bad));

    // An error that is another one each time is progress; the reason given is its line.
    Bench b;
    int n = 0;
    b.vast.before = [&](std::string const&, auto const&) {
        if (auto const m = b.vast.machines.find(1000); m != b.vast.machines.end()) m->second.message = "Error: try " + std::to_string(++n / 3);
    };
    CHECK(!b.Go().error && n > 6);
    Bench c;
    c.start.machines = 1;
    c.vast.rented = [](Machine& m) { m.message = "#7 1.00 Get:1 x\\nError: the reason"; };
    CHECK(c.Go().error.text == "Error: the reason");
}

TEST(vast_second_machine_counts_the_first_one)
{
    // What the first one cost no longer leaves room for the second.
    for (double total : {0.2001, 0.5})
    {
        Bench b;
        b.start.confirmedTotal = total;
        b.vast.rented = [&](Machine& m) {
            if (b.vast.nextId == 1000) m.status = "exited";
        };
        VastStarted const s = b.Go();
        CHECK(s.earlier.size() == 1 && b.vast.Count("PUT") == (total < 0.5 ? 1 : 2));
        CHECK(total < 0.5 ? s.error.kind == Kind::StartFailed && !s.rental : !s.error);
    }
}

TEST(vast_unreadable_folder_overwrites_nothing)
{
    struct Broken : MemoryJournal
    {
        using MemoryJournal::MemoryJournal;
        bool Entries(std::vector<VastEntry>&) override { return false; }
    };
    Bench b;
    VastStarted const s = b.Go();
    VastEntry const before = b.stored.begin()->second;
    Broken journal(b.stored);
    VastLeftovers const l = VastClient(b.vast, b.clock, journal).FindLeftovers(b.cancel);
    CHECK(l.error.kind == Kind::Journal && l.running.size() == 1 && b.stored.begin()->second.offer == before.offer && before.offer != 0);
}

TEST(vast_only_a_clear_answer_counts_as_gone)
{
    // Answers some calls itself, the rest as usual.
    struct Partly : VastTransport
    {
        FakeVast& vast;
        std::function<std::optional<std::string>(std::string const& method, std::string const& path)> own;
        explicit Partly(FakeVast& v) : vast(v) {}
        VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& stop) override
        {
            if (auto const text = own(method, path))
            {
                vast.clock.ms += 100;
                return {State::Answered, 200, *text, {}};
            }
            return vast.Call(method, path, body, stop);
        }
    };
    Bench b;
    Partly partly(b.vast);
    VastClient client(partly, b.clock, b.journal);
    std::string const label = b.journal.NewLabel();
    int64_t const now = b.clock.UnixSeconds();
    auto const put = [&](bool seen) {
        b.journal.KnowFrom(label, b.clock.ms);
        b.stored[label] = {label, 10, 100, 0.1, now, 1000, now, seen};
        return client.FindLeftovers(b.cancel).possible.at(0);
    };

    // A DELETE answered with "success": false, for a machine that was never seen.
    partly.own = [](std::string const& method, auto const&) { return method == "DELETE" ? std::optional<std::string>(R"({"success":false})") : std::nullopt; };
    VastRental const unseen = put(false);
    CHECK(client.Destroy(unseen, 60000).outcome == Outcome::NotConfirmed && !b.stored[label].deleted);
    VastCheck const c = client.Check(unseen, b.cancel);
    CHECK(c.state == VastCheck::State::Unknown && c.error.kind == Kind::NotFound); // not "gone": it may be on its way

    // Looks from before the DELETE was accepted do not count, and that it was is in the journal.
    partly.own = [](std::string const& method, auto const&) { return method == "DELETE" ? std::optional<std::string>(R"({"success":true})") : std::nullopt; };
    b.stored[label].looks = 9;
    CHECK(client.Destroy(unseen, 0).outcome == Outcome::NotConfirmed);
    CHECK(b.stored[label].deleted && b.stored[label].looks == 0);

    // The machine's own page says that it is gone, the list shows its ID, without a label.
    b.vast.machines[1000] = {label, true, 555, 0.1};
    partly.own = [](std::string const&, std::string const& path) { return path == "/api/v0/instances/1000/" ? std::optional<std::string>(R"({"instances":null})") : std::nullopt; };
    CHECK(client.Destroy(put(true), 60000).outcome == Outcome::NotConfirmed && b.stored.count(label) == 1);
    b.vast.machines.erase(1000);

    // The journal has learned the ID since the caller got this rental.
    partly.own = [](auto const&, auto const&) { return std::nullopt; };
    b.stored[label] = {label, 10, 100, 0.1, now};
    VastRental const old = client.FindLeftovers(b.cancel).possible.at(0);
    b.vast.machines[1000] = {label, true, 100, 0.1};
    b.stored[label] = {label, 10, 100, 0.1, now, 1000, now, true};
    CHECK(old.Id() == 0 && client.Destroy(old, 60000).outcome == Outcome::Destroyed && b.vast.Ours() == 0 && b.stored.empty());

    // The PC's clock is put back by a day: the entry does not stay for that long.
    b.stored[label] = {label, 10, 100, 0.1, now + 86400, 1000, now + 86400};
    b.stored[label].tried = true;
    CHECK(client.FindLeftovers(b.cancel).possible.size() == 1);
    b.clock.ms += 600000;
    CHECK(client.FindLeftovers(b.cancel).possible.empty() && b.stored.empty());
}

TEST(vast_clock_jump_does_not_close_a_possible_machine)
{
    Bench b;
    std::string const label = b.journal.NewLabel();
    b.stored[label] = {label, 10, 100, 0.1, b.clock.UnixSeconds()};
    CHECK(b.client.FindLeftovers(b.cancel).possible.size() == 1);
    b.clock.wall += 86400;
    for (int i = 0; i < 5; ++i) CHECK(b.client.FindLeftovers(b.cancel).possible.size() == 1);
    b.clock.ms += 600000;
    CHECK(b.client.FindLeftovers(b.cancel).possible.empty() && b.stored.empty());

    // An hour, but only two looks.
    b.stored[label] = {label, 10, 100, 0.1, b.clock.UnixSeconds()};
    CHECK(b.client.FindLeftovers(b.cancel).possible.size() == 1);
    b.clock.ms += 3700000;
    CHECK(b.client.FindLeftovers(b.cancel).possible.size() == 1 && b.client.FindLeftovers(b.cancel).possible.empty());
}

TEST(vast_unreadable_entry_is_kept)
{
    struct Locked : MemoryJournal
    {
        using MemoryJournal::MemoryJournal;
        bool Entries(std::vector<VastEntry>& out) override
        {
            out.clear();
            for (auto const& e : entries)
            {
                VastEntry x;
                x.label = e.first;
                x.unreadable = true;
                out.push_back(x);
            }
            return true;
        }
    };
    Bench b;
    std::string const label = b.journal.NewLabel();
    b.stored[label] = {label, 10, 100, 0.1, b.clock.UnixSeconds(), 1000, b.clock.UnixSeconds(), true};
    Locked journal(b.stored);
    VastClient client(b.vast, b.clock, journal);
    for (int i = 0; i < 6; ++i)
    {
        VastLeftovers const l = client.FindLeftovers(b.cancel);
        CHECK(l.running.empty() && l.possible.size() == 1 && l.possible[0].Label() == label && b.stored[label].id == 1000);
        b.clock.ms += 3600000;
    }
    CHECK(client.Start(b.start, b.cancel).error.kind == Kind::OpenRental);
    b.vast.machines[1000] = {label, false, 100, 0.1};
    VastLeftovers const l = client.FindLeftovers(b.cancel);
    CHECK(l.running.size() == 1 && l.running[0].Id() == 1000 && !l.error && b.stored[label].id == 1000);
}

TEST(vast_note_names_its_key)
{
    Bench b;
    b.vast.mark = kKeyA;
    VastStarted const s = b.Go();
    CHECK(s.rental && !s.error && b.stored.size() == 1 && b.stored.begin()->second.key == kKeyA && !b.client.OtherKey(*s.rental));
    Bench c; // a transport that does not tell
    CHECK(c.Go().rental && c.stored.size() == 1 && c.stored.begin()->second.key.empty());
    // One that turns up without a note.
    Bench d;
    d.vast.mark = kKeyA;
    std::string const label = d.journal.NewLabel();
    d.vast.machines[1000] = {label, false, 100, 0.1};
    CHECK(d.client.FindLeftovers(d.cancel).running.size() == 1 && d.stored[label].key == kKeyA);
}

// The absence of a machine from another account says nothing, however long and however it was left.
TEST(vast_machine_of_another_key_is_kept)
{
    Bench b;
    b.vast.mark = kKeyA;
    int64_t const now = b.clock.UnixSeconds();
    std::vector<VastEntry> notes;
    for (int i = 0; i < 6; ++i)
    {
        VastEntry e{b.journal.NewLabel(), 10, 100 + i, 0.1, now - 90000, 1000 + i, now - 90000};
        e.key = kKeyA;
        if (i == 0) e.seen = true;                             // it ran
        if (i == 1) e.deleted = true, e.looks = 1;             // one look before it would be gone
        if (i == 2) e.tried = true;                            // DELETE did not know it, and its time is over
        if (i == 3) e.id = e.idTime = 0, e.looks = 3, e.missingSince = now - 90000; // the renting was unclear
        if (i == 4) e.id = e.idTime = 0, e.foreign = true;
        if (i == 5) e.seen = true, e.deleted = true, e.looks = 1;
        notes.push_back(e);
        b.stored[e.label] = e;
        if (i != 3 && i != 4) b.vast.machines[e.id] = {e.label, false, e.machine, 0.1};
    }
    auto const untouched = [&] {
        return b.stored.size() == notes.size() && std::all_of(notes.begin(), notes.end(), [&](VastEntry const& e) { return Same(b.stored[e.label], e); });
    };
    for (int start = 0; start < 3; ++start) // each time the application anew
    {
        Stranger other(b);
        std::string const own = other.journal.NewLabel(); // and something of that account's own
        other.vast.machines[2000] = {own, false, 300, 0.2};
        for (int i = 0; i < 40; ++i)
        {
            VastLeftovers const l = other.client.FindLeftovers(b.cancel);
            CHECK(!l.error && l.elsewhere.empty() && l.running.size() == 1 && l.running[0].Label() == own && !l.running[0].OtherKey());
            CHECK(l.possible.size() == notes.size() && std::all_of(l.possible.begin(), l.possible.end(), [](VastRental const& r) { return r.OtherKey(); }));
            b.stored.erase(own);
            CHECK(untouched());
            for (VastRental const& r : l.possible)
            {
                if (i % 10) break;
                int64_t const ms = b.clock.ms;
                VastDestroyed const d = other.client.Destroy(r, 600000);
                CHECK(d.outcome == Outcome::NotConfirmed && d.last.kind == Kind::OtherKey && d.looked && b.clock.ms - ms < 5000);
                VastRental asked = r;
                VastCheck const c = other.client.Check(asked, b.cancel);
                CHECK(c.state != VastCheck::State::Gone && c.error);
            }
            CHECK(untouched());
            b.clock.ms += 120000;
        }
        CHECK(other.vast.Count("DELETE") == 0 && other.client.Start(b.start, b.cancel).error.kind == Kind::OpenRental && other.vast.Count("PUT") == 0);
    }
    // The key is back: everything goes on.
    VastLeftovers const l = b.client.FindLeftovers(b.cancel);
    CHECK(!l.error && l.running.size() == 4 && !l.running[0].OtherKey());
    for (VastRental const& r : l.running) CHECK(b.client.Destroy(r, 60000).outcome == Outcome::Destroyed);
    CHECK(b.vast.Ours() == 0 && b.vast.foreignDeletes == 0);
}

// Another key of the same account: the machine is shown under its label, and is ours to destroy.
TEST(vast_other_key_that_shows_the_machine)
{
    for (int way = 0; way < 5; ++way)
    {
        Bench b;
        b.vast.mark = kKeyA;
        VastStarted const s = b.Go();
        VastEntry const before = b.stored.begin()->second;
        b.vast.mark = kKeyB;
        CHECK(b.client.OtherKey(*s.rental));
        if (way == 4) // shown, but without a label: that may be another account's
        {
            b.vast.machines[1000].labelNull = true;
            VastLeftovers const l = b.client.FindLeftovers(b.cancel);
            CHECK(l.running.empty() && l.possible.size() == 1 && l.possible[0].OtherKey() && Same(b.stored.begin()->second, before));
            CHECK(b.client.Destroy(*s.rental, 60000).last.kind == Kind::OtherKey && b.vast.Count("DELETE") == 0 && Same(b.stored.begin()->second, before));
            continue;
        }
        bool broken = way == 3;
        b.vast.fault = [&](std::string const&, std::string const& path) {
            if (broken) return Fault::ErrorBefore; // nothing can be read
            // The list cannot at first, the machine can.
            return way == 2 && path.starts_with("/api/v1/") && b.stored.begin()->second.key == kKeyA ? Fault::ErrorBefore : Fault::None;
        };
        if (way == 0) CHECK(b.client.FindLeftovers(b.cancel).running.size() == 1 && b.stored.begin()->second.key == kKeyB);
        if (way == 3)
        {
            VastDestroyed const d = b.client.Destroy(*s.rental, 60000);
            CHECK(d.outcome == Outcome::NotConfirmed && d.last.kind == Kind::OtherKey && !d.looked && b.vast.Count("DELETE") == 0 && Same(b.stored.begin()->second, before));
            broken = false;
        }
        VastDestroyed const d = b.client.Destroy(*s.rental, 60000);
        CHECK(d.outcome == Outcome::Destroyed && b.vast.Ours() == 0 && b.stored.empty() && b.Accounted());
    }
}

// Of an older version: nothing is known about its key, and it is as it always was. Its absence gives it no key either.
TEST(vast_note_without_a_key)
{
    Bench b;
    std::string const label = b.journal.NewLabel();
    b.stored[label] = {label, 10, 100, 0.1, b.clock.UnixSeconds() - 9000, 1000, b.clock.UnixSeconds() - 9000, false, true};
    Stranger other(b);
    VastLeftovers const l = other.client.FindLeftovers(b.cancel);
    CHECK(l.possible.size() == 1 && !l.possible[0].OtherKey() && b.stored.size() == 1 && b.stored[label].key.empty() && b.stored[label].looks == 1);
    CHECK(other.client.Forget(label).kind == Kind::OpenRental && b.stored.size() == 1);
    CHECK(other.client.FindLeftovers(b.cancel).possible.empty() && b.stored.empty());
    // Shown, it has one from then on.
    b.stored[label] = {label, 10, 100, 0.1, b.clock.UnixSeconds(), 1000, b.clock.UnixSeconds(), true};
    b.vast.machines[1000] = {label, false, 100, 0.1};
    b.vast.mark = kKeyA;
    CHECK(b.client.FindLeftovers(b.cancel).running.size() == 1 && b.stored[label].key == kKeyA);
}

TEST(vast_forget)
{
    Bench b;
    b.vast.mark = kKeyA;
    VastStarted const s = b.Go();
    std::string const label = s.rental->Label();
    CHECK(b.client.Forget(label).kind == Kind::OpenRental && b.client.Forget(label, &*s.rental).kind == Kind::OpenRental && b.stored.size() == 1);
    b.vast.mark.clear(); // it cannot be told
    CHECK(b.client.Forget(label).kind == Kind::OpenRental && b.stored.size() == 1);
    b.vast.mark = kKeyA;
    Stranger other(b);
    b.stored[label].unreadable = true;
    CHECK(other.client.Forget(label).kind == Kind::Journal && b.stored.size() == 1);
    b.stored[label].unreadable = false;
    // What the note says counts, not what a copy from before says.
    b.stored[label].key = kKeyB;
    CHECK(other.client.Forget(label, &*s.rental).kind == Kind::OpenRental && b.stored.size() == 1);
    b.stored[label].key = kKeyA;
    CHECK(!other.client.Forget(label) && b.stored.empty());
    CHECK(other.vast.calls.empty()); // vast.ai has no say in it
    CHECK(!other.client.Forget(label) && !other.client.Forget(label, &*s.rental)); // it is gone already
    CHECK(b.client.Forget(label, &*s.rental).kind == Kind::OpenRental);
    CHECK(other.client.Start(b.start, b.cancel).error.kind != Kind::OpenRental);
    // It was not gone: with its own key it is found all the same, by the label.
    b.stored.clear();
    CHECK(b.client.FindLeftovers(b.cancel).running.size() == 1 && b.stored.size() == 1 && b.Accounted());
}

TEST(vast_journal_keeps_the_key)
{
    TempFolder t;
    std::string label;
    std::vector<VastEntry> e;
    {
        VastJournal j(t.path);
        CHECK(!j.Open());
        label = j.NewLabel();
        VastEntry note{label, 1, 2, 0.123, 1800000000, 77, 1800000009, true, true, 4, 5, true, true};
        CHECK(j.Save(note) && j.Entries(e) && e.size() == 1 && Same(e[0], note));
        note.key = kKeyA;
        CHECK(j.Save(note) && j.Entries(e) && e.size() == 1 && Same(e[0], note));
    }
    // As the version before wrote it, and with something that no version writes.
    std::string const old = "{\"label\": \"" + label + "\", \"offer\": 1, \"machine\": 2, \"price\": 0.123, \"time\": 1800000000, \"instance\": 77, \"instance_time\": 1800000009, "
                            "\"seen\": 1, \"deleted\": 0, \"looks\": 4, \"missing_since\": 5, \"tried\": 1, \"foreign\": 0";
    VastJournal j(t.path);
    CHECK(!j.Open());
    t.Write((label + ".json").c_str(), old + "}\n");
    CHECK(j.Entries(e) && e.size() == 1 && Same(e[0], {label, 1, 2, 0.123, 1800000000, 77, 1800000009, true, false, 4, 5, true, false}) && j.Damaged().empty());
    t.Write((label + ".json").c_str(), old + ", \"key\": 5}\n");
    CHECK(j.Entries(e) && e.size() == 1 && e[0].id == 77 && e[0].key == "?" && j.Damaged().empty());
}

TEST(vast_start_tells_what_it_does)
{
    using Event = VastEvent::Kind;
    Bench b;
    int n = 0;
    b.vast.rented = [&](Machine& m) {
        if (n++ == 0) m.status = "exited";
        m.price += 0.01;
    };
    std::vector<Event> seen;
    int64_t since = 0;
    std::string label;
    b.start.events = [&](VastEvent const& e) {
        if (e.kind != Event::Waiting || seen.empty() || seen.back() != Event::Waiting) seen.push_back(e.kind);
        if (e.kind == Event::Renting)
        {
            CHECK(e.rental && e.rental->Id() == 0 && e.rental->Machine() == e.offer.machine);
            if (e.rental) label = e.rental->Label();
        }
        if (e.kind == Event::Rented)
        {
            CHECK(e.rental && e.rental->Id() != 0 && e.rental->Label() == label && e.offer.machine == e.rental->Machine() && e.time == e.rental->Since());
            since = e.time;
        }
        if (e.kind == Event::Waiting) CHECK(!e.text.empty());
        throw 1; // the caller's trouble, not ours
    };
    VastStarted const s = b.Go();
    CHECK(!s.error && s.rental && s.rental->Since() == since);
    CHECK((seen == std::vector<Event>{Event::Renting, Event::Rented, Event::Waiting, Event::Destroying, Event::TryingAnother, Event::Renting, Event::Rented,
                                      Event::Waiting}));
    CHECK(s.earlier.size() == 1);
    if (s.earlier.empty()) return;
    CHECK(s.earlier[0].offer.machine == 100 && s.earlier[0].seconds > 5 && s.earlier[0].seconds < 60);
    CHECK(std::abs(s.earlier[0].offer.perHour - 0.11) < 1e-9 && std::abs(s.offer.perHour - 0.12) < 1e-9); // what the machine says
}

TEST(vast_abandon_returns_at_once)
{
    int with = 0;
    for (bool lost : {false, true})
        for (int at = 0; at < 40; ++at)
        {
            Bench b;
            std::atomic<bool> abandon{false};
            b.vast.runDelay = 3600000;
            b.vast.fault = [&](std::string const& method, auto const&) {
                return method == "PUT" ? (lost ? Fault::LostAfter : Fault::None) : method == "DELETE" ? Fault::ErrorBefore : Fault::None;
            };
            b.vast.cancel = &abandon;
            b.vast.cancelAt = at;
            int64_t set = 0;
            b.vast.before = [&](auto const&, auto const&) {
                if (static_cast<int>(b.vast.calls.size()) == at) set = b.clock.ms;
            };
            if (at % 2) b.vast.after = [&](std::string const& method) { // and in the middle of the cleaning up
                if (method == "PUT") b.cancel = true;
            };
            VastStarted const s = b.client.Start(b.start, b.cancel, &abandon);
            if (!abandon) continue;
            CHECK(s.error && b.clock.ms - set <= 31000 && static_cast<int>(b.vast.calls.size()) == at + 1); // no further call; 30 s is the fake's
            CHECK(b.Accounted() && (b.vast.Ours() == 0 || (s.rental && s.rental->Label() == b.stored.begin()->first)));
            with += s.rental.has_value();
        }
    CHECK(with > 40);
}

TEST(vast_check_looks_once)
{
    using Is = VastCheck::State;
    Bench b;
    VastStarted const s = b.Go();
    size_t const calls = b.vast.calls.size();
    VastCheck c = b.client.Check(*s.rental, b.cancel);
    CHECK(c.state == Is::Running && c.status == "running" && !c.error && b.vast.calls.size() == calls + 1);
    Machine& m = b.vast.machines[1000];
    m.status = "exited";
    m.message = "out of\\nmoney";
    c = b.client.Check(*s.rental, b.cancel);
    CHECK(c.state == Is::NotRunning && c.status == "exited" && c.message == "out of money");
    m.labelNull = true;
    CHECK(b.client.Check(*s.rental, b.cancel).state == Is::NotRunning); // on the machine that was rented
    m.machine = 555;
    CHECK(b.client.Check(*s.rental, b.cancel).error.kind == Kind::WrongMachine);
    m.labelNull = false;
    m.label = "other";
    c = b.client.Check(*s.rental, b.cancel);
    CHECK(c.state == Is::Unknown && c.error.kind == Kind::WrongMachine);
    CHECK(b.vast.Count("DELETE") == 0);

    Bench d;
    VastStarted const t = d.Go();
    d.vast.fault = [](auto const&, auto const&) { return Fault::ErrorBefore; };
    CHECK(d.client.Check(*t.rental, d.cancel).state == Is::Unknown);
    d.vast.fault = nullptr;
    d.vast.machines.erase(1000);
    CHECK(d.client.Check(*t.rental, d.cancel).state == Is::Gone);
}

// Everything goes wrong at random, over and over: lost, slow and refused calls, storms of "too many requests", machines
// that show up minutes late, jumps of the wall clock, cancels, and the application ending at any call and starting again.
// Whatever happens, no second machine is rented while one of ours may run, no foreign one is destroyed, no ignored one
// is rented, and every machine of ours is in the journal or found by the search for leftovers.
TEST(vast_random_faults)
{
    struct Crash {};
    std::mt19937 random(20261224);
    auto const chance = [&](int percent) { return static_cast<int>(random() % 100) < percent; };
    int started = 0, open = 0, crashes = 0, late = 0, refused = 0, rentals = 0, bad = 0;
    for (int round = 0; round < 4000; ++round)
    {
        Bench b;
        FakeVast& v = b.vast;
        std::atomic<bool> abandon{false};
        int const rate = std::vector<int>{0, 5, 20, 50, 80}[random() % 5];
        int const slow = std::vector<int>{0, 0, 5, 30}[random() % 4], jumps = chance(30) ? 5 : 0;
        int64_t storm = 0; // until then every call is refused
        int crashIn = -1, stopIn = -1; // calls until the application ends, or the user stops it
        bool plain = false; // the call under way is answered: its machine's ID becomes known
        std::string trouble;
        auto const expect = [&](bool ok, char const* what) {
            if (!ok && trouble.empty()) trouble = what;
        };
        v.runDelay = chance(10) ? 3600000 : static_cast<int64_t>(random() % 90000);
        v.goneDelay = chance(30) ? static_cast<int64_t>(random() % 60000) : 0;
        v.lateRefused = chance(50);
        v.lateIgnored = chance(20);
        v.fault = [&](auto const&, auto const&) {
            if (stopIn >= 0 && stopIn-- == 0)
            {
                b.cancel = true;
                if (chance(50)) abandon = true;
            }
            if (chance(slow)) b.clock.ms += static_cast<int64_t>(random() % 70000);
            if (chance(jumps)) b.clock.wall += static_cast<int64_t>(random() % 400000) - 100000;
            if (chance(rate / 10)) storm = b.clock.ms + static_cast<int64_t>(random() % 120000);
            Fault const f = b.clock.ms < storm ? Fault::TooMany : chance(rate) ? static_cast<Fault>(1 + random() % 8) : Fault::None;
            if (crashIn == 0 && chance(50)) throw Crash{};
            plain = f == Fault::None && crashIn != 0;
            return f;
        };
        v.after = [&](auto const&) {
            if (chance(slow)) b.clock.ms += static_cast<int64_t>(random() % 70000);
            if (crashIn >= 0 && crashIn-- == 0) throw Crash{};
        };
        v.rented = [&](Machine& m) {
            ++rentals;
            m.shownAt = chance(40) ? b.clock.ms + static_cast<int64_t>(random() % 420000) : 0;
            late += m.shownAt > b.clock.ms + 60000;
            if (chance(5)) m.price = 0.4;
            if (chance(5)) m.machine = 4242;
            // Without a label and with the ID lost, nothing can find it: only the watchdog in it helps.
            if (plain && chance(3)) m.labelNull = true;
            if (chance(5)) m.status = "exited";
            for (auto const& [id, other] : v.machines)
                expect(id == kForeignId || other.letGo, "a second machine was rented");
        };
        // Those that the client must know of.
        auto const running = [&] {
            v.Clean();
            return std::count_if(v.machines.begin(), v.machines.end(), [&](auto const& m) {
                return m.first != kForeignId && !m.second.letGo;
            });
        };
        auto const isGone = [&](VastRental const& rental) {
            v.Clean();
            return std::none_of(v.machines.begin(), v.machines.end(), [&](auto const& m) { return m.second.label == rental.Label() && !m.second.letGo; });
        };
        b.start.limits.ignoredByHand = {100 + random() % 6};
        VastOffer dear = b.start.candidates[0];
        dear.id = 50;
        dear.machine = 150;
        dear.perHour = 0.3;
        b.start.candidates.insert(b.start.candidates.begin() + static_cast<int>(random() % 6), dear);

        std::optional<MemoryJournal> journal(std::in_place, b.stored);
        std::optional<VastClient> client(std::in_place, v, b.clock, *journal);
        std::optional<VastRental> rental;
        auto const restart = [&] {
            client.reset();
            journal.emplace(b.stored);
            client.emplace(v, b.clock, *journal);
            rental.reset();
        };
        for (int step = 0; step < 6; ++step)
        {
            b.cancel = abandon = false;
            stopIn = chance(30) ? static_cast<int>(random() % 40) : -1;
            crashIn = chance(25) ? static_cast<int>(random() % 30) : -1;
            try
            {
                switch (step == 0 ? 0 : random() % 5)
                {
                case 0:
                case 1:
                {
                    for (auto& a : v.asks) a.second.taken = chance(30);
                    v.asks[50] = {150, 0.3};
                    VastStarted const s = client->Start(b.start, b.cancel, &abandon);
                    if (s.error.kind == Kind::OpenRental)
                    {
                        ++refused;
                        break;
                    }
                    rental = s.rental;
                    if (!s.error)
                    {
                        ++started;
                        Machine const& m = v.machines[s.rental->Id()];
                        expect(running() == 1 && m.price <= 0.201 && m.machine == s.offer.machine, "started, but not what was asked for");
                    }
                    else if (!s.rental) expect(running() == 0, "Start says that nothing runs");
                    break;
                }
                case 2:
                case 3:
                {
                    VastLeftovers const l = client->FindLeftovers(b.cancel);
                    if (!l.error && l.running.empty() && l.possible.empty()) expect(running() == 0, "the search says that nothing is left");
                    if (chance(50)) break;
                    for (auto const* list : {&l.running, &l.possible})
                        for (VastRental const& r : *list)
                            if (client->Destroy(r, static_cast<int64_t>(random() % 900000), &abandon).outcome == Outcome::Destroyed)
                                expect(isGone(r), "a leftover is said to be destroyed");
                    break;
                }
                default:
                    if (rental)
                    {
                        if (client->Destroy(*rental, static_cast<int64_t>(random() % 900000), &abandon).outcome == Outcome::Destroyed)
                            expect(isGone(*rental), "it is said to be destroyed");
                        else ++open;
                    }
                }
            }
            catch (Crash const&)
            {
                ++crashes;
                restart();
            }
            if (chance(10)) restart();
            if (chance(20)) b.clock.ms += static_cast<int64_t>(random() % 1200000);
            v.Clean();
            for (auto const& [id, m] : v.machines) expect(id == kForeignId || m.letGo || b.stored.count(m.label), "a machine that is not in the journal");
        }
        // A better day: everything is found, and goes.
        v.fault = nullptr;
        v.after = nullptr;
        b.cancel = false;
        restart();
        b.clock.ms += 420000;
        for (int i = 0; i < 2; ++i)
        {
            VastLeftovers const l = client->FindLeftovers(b.cancel);
            for (auto const& [id, m] : v.machines)
                expect(id == kForeignId || m.goneAt <= b.clock.ms || b.stored.count(m.label) || (m.letGo && m.labelNull), "a machine that the search did not find");
            for (auto const* list : {&l.running, &l.possible})
                for (VastRental const& r : *list)
                    if (r.Id() != 0) client->Destroy(r, 900000);
        }
        v.Clean();
        for (auto const& [id, m] : v.machines) expect(id == kForeignId || (m.labelNull && (m.machine == 4242 || m.letGo)), "a machine that cannot be destroyed");
        expect(v.foreignDeletes == 0 && v.machines.count(kForeignId) == 1, "a foreign machine was destroyed");
        for (int64_t m : v.rentedMachines) expect(m != 150 && static_cast<uint64_t>(m) != b.start.limits.ignoredByHand[0], "a machine that must not be rented");
        if (!trouble.empty() && ++bad <= 5) std::printf("  round %d, fault rate %d %%: %s\n", round, rate, trouble.c_str());
    }
    std::printf("  %d rentals (%d over a minute late), %d started, %d crashes, %d not confirmed at first, %d refused for an open entry\n", rentals, late, started,
                crashes, open, refused);
    CHECK(bad == 0 && started > 500 && late > 200 && crashes > 1000 && open > 100 && refused > 500);
}
