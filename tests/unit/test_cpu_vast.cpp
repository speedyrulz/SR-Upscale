// Tests of the vast.ai client (Vast.cpp) against a made-up vast.ai in memory. No connection is made and no time passes.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "Vast.h"
#include "json.h"
#include "test.h"

using namespace srup_app;
namespace fs = std::filesystem;
using Kind = VastError::Kind;
using Outcome = VastDestroyed::Outcome;
using State = VastReply::State;

namespace
{
    // Four offers of a real search on 2026-12-24, without the fields the client does not read.
    char const kSample[] = R"({"offers": [
{"id": 66976191, "machine_id": 135918, "verification": "verified", "rentable": true, "rented": false, "is_bid": false, "num_gpus": 1, "gpu_arch": "nvidia", "cpu_arch": "amd64", "compute_cap": 860, "cuda_max_good": 13.5, "gpu_ram": 12288, "reliability": 0.9989425, "direct_port_count": 49, "disk_space": 35.05, "dph_total": 0.05888888888888889, "duration": 546283.0604379177, "hosting_type": 0, "dlperf": 11.041070844, "inet_down": 717.8, "inet_up": 419.1, "inet_down_cost": 0.00390625, "inet_up_cost": 0.00390625, "gpu_name": "RTX 3060", "geolocation": "South Korea, KR"},
{"id": 66107317, "machine_id": 38778, "verification": "verified", "rentable": true, "rented": false, "is_bid": false, "num_gpus": 1, "gpu_arch": "nvidia", "cpu_arch": "amd64", "compute_cap": 890, "cuda_max_good": 12.8, "gpu_ram": 16380, "reliability": 0.996766, "direct_port_count": 24, "disk_space": 344.8100851815243, "dph_total": 0.10055555555555556, "duration": 8319087.060437918, "hosting_type": 0, "dlperf": 22.535070844, "inet_down": 127.9, "inet_up": 97.0, "inet_down_cost": 0.0026041666666666665, "inet_up_cost": 0.00390625, "gpu_name": "RTX 4060 Ti", "geolocation": "China, CN"},
{"id": 65328677, "machine_id": 160764, "verification": "verified", "rentable": true, "rented": false, "is_bid": false, "num_gpus": 1, "gpu_arch": "nvidia", "cpu_arch": "amd64", "compute_cap": 1200, "cuda_max_good": 13.2, "gpu_ram": 16311, "reliability": 0.9881509, "direct_port_count": 198, "disk_space": 1330.0, "dph_total": 0.10166666666666667, "duration": 3269140.0604379177, "hosting_type": 0, "dlperf": 38.334070844, "inet_down": 334.5, "inet_up": 148.3, "inet_down_cost": 0.0026041666666666665, "inet_up_cost": 0.00390625, "gpu_name": "RTX 5060 Ti", "geolocation": "Hungary, HU"},
{"id": 60862970, "machine_id": 146157, "verification": "verified", "rentable": true, "rented": false, "is_bid": false, "num_gpus": 1, "gpu_arch": "nvidia", "cpu_arch": "amd64", "compute_cap": 1200, "cuda_max_good": 13.4, "gpu_ram": 12227, "reliability": 0.9988158, "direct_port_count": 49, "disk_space": 170.0, "dph_total": 0.12833333333333335, "duration": 32062727.060437918, "hosting_type": 0, "dlperf": 49.917070844, "inet_down": 521.8, "inet_up": 246.9, "inet_down_cost": 0.00390625, "inet_up_cost": 0.00390625, "gpu_name": "RTX 5070", "geolocation": "South Korea, KR"}
], "truncated": false})";

    std::string const kImage = "ghcr.io/speedyrulz/srup-worker@sha256:" + std::string(64, 'a');
    char const kSshKey[] = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA test\n";
    char const kForeign[] = "rulz-trainer-x";
    int64_t const kForeignId = 500;

    struct FakeClock : VastClock
    {
        int64_t ms = 0, wall = 1800000000;
        int64_t NowMs() override { return ms; }
        int64_t UnixSeconds() override { return wall + ms / 1000; }
        void Sleep(int64_t t) override { ms += t; }
    };

    // Keeps the entries in memory; it can refuse to write.
    struct MemoryJournal : VastJournal
    {
        MemoryJournal() : VastJournal({}) { m_install = "0123456789abcdef"; }
        bool Open() override { return true; }
        bool Entries(std::vector<VastEntry>& out) override
        {
            out.clear();
            for (auto const& [label, e] : entries) out.push_back(e);
            return true;
        }
        bool Save(VastEntry const& e) override
        {
            if (full) return false;
            entries[e.label] = e;
            return true;
        }
        bool Close(std::string const& label) override
        {
            entries.erase(label);
            return true;
        }
        std::map<std::string, VastEntry> entries;
        bool full = false;
    };

    enum class Fault
    {
        None,
        NotSent,
        LostBefore, // the line drops before the server acts
        LostAfter,  // and after it
        TooMany,    // 429
        ErrorBefore, // 503, nothing done
        ErrorAfter,  // 502, done all the same
        Garbage,     // done, but the answer is a web page
        Cut          // done, but the answer ends in the middle
    };

    struct Machine
    {
        std::string label;
        bool labelNull = false;
        int64_t machine = 0;
        double price = 0;
        int64_t shownAt = 0;       // before that no call shows it
        int64_t runsAt = 0;
        int64_t goneAt = INT64_MAX; // DELETE was accepted: it goes away then
        std::string status{}, message{}; // instead of the ordinary ones
        bool ssh = false;
    };

    std::string Str(std::string const& s) { return "\"" + s + "\""; }

    struct FakeVast : VastTransport
    {
        FakeClock& clock;
        explicit FakeVast(FakeClock& c) : clock(c) { machines[kForeignId] = {kForeign, false, 900, 0.4}; }

        struct Ask
        {
            int64_t machine;
            double price;
            bool taken = false;
        };
        std::map<int64_t, Ask> asks;
        std::map<int64_t, Machine> machines;
        std::string offers = kSample;
        int64_t nextId = 1000;
        int64_t showDelay = 0, runDelay = 60000, goneDelay = 0; // ms
        std::function<Fault(std::string const& method, std::string const& path)> fault;
        std::function<void(Machine&)> rented; // changes a machine just rented
        std::function<void(std::string const& method, std::string const& body)> before;
        std::atomic<bool>* cancel = nullptr;
        int cancelAt = -1; // the call during which the user cancels

        struct Sent
        {
            std::string method, path, body;
        };
        std::vector<Sent> calls;
        int foreignDeletes = 0, second = 0, maxOurs = 0;
        std::vector<int64_t> rentedMachines;

        int Count(std::string const& method) const
        {
            return static_cast<int>(std::count_if(calls.begin(), calls.end(), [&](Sent const& s) { return s.method == method; }));
        }
        void Clean()
        {
            std::erase_if(machines, [&](auto const& m) { return m.second.goneAt <= clock.ms; });
        }
        int Ours()
        {
            Clean();
            return static_cast<int>(std::count_if(machines.begin(), machines.end(), [](auto const& m) { return m.first != kForeignId && m.second.label != "other"; }));
        }

        std::string Show(int64_t id, Machine const& m) const
        {
            bool const runs = clock.ms >= m.runsAt;
            std::string const status = !m.status.empty() ? m.status : runs ? "running" : "loading";
            std::ostringstream s;
            s.precision(17);
            s << "{\"id\":" << id << ",\"label\":" << (m.labelNull ? "null" : Str(m.label)) << ",\"machine_id\":" << m.machine << ",\"actual_status\":" << Str(status)
              << ",\"status_msg\":" << (m.message.empty() ? "null" : Str(m.message)) << ",\"dph_total\":" << m.price
              << ",\"public_ipaddr\":\"203.0.113.7\\n\",\"ssh_host\":\"ssh5.vast.ai\",\"ssh_port\":12345,\"instance_api_key\":\"SECRET\",\"ports\":"
              << (runs ? "{\"22/tcp\":[{\"HostIp\":\"0.0.0.0\",\"HostPort\":\"40022\"}]}" : "null") << "}";
            return s.str();
        }

        VastReply Answer(int status, std::string body) const { return {State::Answered, status, std::move(body), {}}; }

        VastReply Act(std::string const& method, std::string const& path, std::string const& body)
        {
            Clean();
            if (path == "/api/v0/bundles/") return Answer(200, offers);
            if (path == "/api/v0/users/current/") return Answer(200, R"({"id":1,"can_pay":true,"balance":0,"credit":12.5,"email":"x"})");
            if (path.starts_with("/api/v0/asks/"))
            {
                auto const ask = asks.find(std::stoll(path.substr(13)));
                if (ask == asks.end() || ask->second.taken) return Answer(404, R"({"success":false,"error":"no_such_ask","msg":"gone"})");
                if (Ours() > 0) ++second;
                srup::Json const j = srup::Json::parse(body);
                Machine m{j["label"].str(), false, ask->second.machine, ask->second.price, clock.ms + showDelay, clock.ms + runDelay};
                ask->second.taken = true;
                rentedMachines.push_back(m.machine);
                if (rented) rented(m);
                machines[nextId] = m;
                maxOurs = std::max(maxOurs, Ours());
                return Answer(200, "{\"success\":true,\"new_contract\":" + std::to_string(nextId++) + ",\"instance_api_key\":\"SECRET\"}");
            }
            if (path.starts_with("/api/v1/instances/"))
            {
                size_t const at = path.find("after_token=");
                int64_t const after = at == std::string::npos ? 0 : std::stoll(path.substr(at + 12));
                std::string list, next = "null";
                int n = 0;
                for (auto const& [id, m] : machines)
                {
                    if (id <= after || clock.ms < m.shownAt) continue;
                    if (n == 25)
                    {
                        next = Str(std::to_string(id - 1));
                        break;
                    }
                    list += (n++ ? "," : "") + Show(id, m);
                }
                return Answer(200, "{\"success\":true,\"instances\":[" + list + "],\"next_token\":" + next + "}");
            }
            int64_t const id = std::stoll(path.substr(18));
            auto const m = machines.find(id);
            bool const there = m != machines.end() && clock.ms >= m->second.shownAt;
            if (method == "DELETE")
            {
                if (id == kForeignId || (m != machines.end() && m->second.label == "other")) ++foreignDeletes;
                if (m == machines.end()) return Answer(404, R"({"success":false,"error":"no_such_instance"})");
                m->second.goneAt = std::min(m->second.goneAt, clock.ms + goneDelay);
                return Answer(200, R"({"success":true})");
            }
            if (method == "POST")
            {
                if (!there) return Answer(400, R"({"success":false,"error":"no","msg":"not yet"})");
                m->second.ssh = true;
                return Answer(200, R"({"success":true})");
            }
            return Answer(200, "{\"instances\":" + (there ? Show(id, m->second) : "null") + "}");
        }

        VastReply Call(char const* method, std::string const& path, std::string const& body, std::atomic<bool> const& stop) override
        {
            if (before) before(method, body);
            calls.push_back({method, path, body});
            clock.ms += 100;
            Fault f = fault ? fault(method, path) : Fault::None;
            bool const cancelled = cancel && static_cast<int>(calls.size()) - 1 == cancelAt;
            if (cancelled) *cancel = true;
            // A cancel cuts the call short, if it listens, and the server may have acted.
            if (cancelled && &stop == cancel) f = calls.size() % 2 ? Fault::LostAfter : Fault::LostBefore;
            if (f == Fault::NotSent) return {State::NotSent, 0, {}, "no route"};
            if (f == Fault::LostBefore) return {State::Unknown, 0, {}, "timeout"};
            if (f == Fault::TooMany) return Answer(429, R"({"detail":"API requests too frequent endpoint threshold=4.5"})");
            if (f == Fault::ErrorBefore) return Answer(503, "<html>busy</html>");
            VastReply r = Act(method, path, body);
            if (f == Fault::LostAfter)
            {
                clock.ms += 30000;
                return {State::Unknown, 0, {}, "timeout"};
            }
            if (f == Fault::ErrorAfter) return Answer(502, "<html>bad gateway</html>");
            if (f == Fault::Garbage) r.body = "<html>hello</html>";
            if (f == Fault::Cut) r.body.resize(r.body.size() / 2);
            return r;
        }
    };

    struct Bench
    {
        FakeClock clock;
        MemoryJournal journal;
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
        VastReply Call(char const* method, std::string const& path, std::string const& body, std::atomic<bool> const& c) override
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
}

TEST(vast_journal_survives_damage)
{
    TempFolder t;
    fs::path const folder = t.path / "new" / "vast";
    std::string label;
    {
        VastJournal j(folder);
        CHECK(j.Open());
        label = j.NewLabel();
        CHECK(label.size() == 38 && j.OurPrefix(label) && label != j.NewLabel());
        CHECK(!j.OurPrefix("srup-0000000000000000-0000000000000000") && !j.OurPrefix(kForeign));
        CHECK(j.Save({label, 1, 2, 0.123, 1800000000, 0, 0}) && j.Save({label, 1, 2, 0.123, 1800000000, 77, 5}));
        CHECK(!j.Save({"../x", 1, 2, 0.1, 1, 1, 0}));
    }
    std::vector<VastEntry> e;
    VastJournal j(folder);
    CHECK(j.Open() && j.OurPrefix(label));
    CHECK(j.Entries(e) && e.size() == 1 && e[0].label == label && e[0].id == 77 && e[0].perHour == 0.123 && e[0].time == 1800000000 && e[0].missingSince == 5);
    CHECK(j.Damaged().empty());

    // A damaged entry is still a machine to look for, and what it held is kept.
    std::ofstream(folder / (label + ".json"), std::ios::binary) << "{\"label\": \"sr";
    CHECK(j.Entries(e) && e.size() == 1 && e[0].label == label && e[0].id == 0 && j.Damaged().size() == 1);
    CHECK(fs::file_size(folder / (label + ".json.damaged")) == 13);
    CHECK(j.Entries(e) && e.size() == 1 && j.Damaged().size() == 1);

    // Without the old install ID the entry still counts.
    std::ofstream(folder / "install-id", std::ios::binary) << "?";
    VastJournal k(folder);
    CHECK(k.Open() && !k.OurPrefix(label) && k.Damaged().size() == 1 && k.Entries(e) && e.size() == 1);
    CHECK(k.Close(label) && k.Close(label) && k.Entries(e) && e.empty());

    // A file where the folder should be.
    VastJournal none(t.Write("file", "x"));
    CHECK(!none.Open());
}

TEST(vast_start_rents_one_machine)
{
    TempFolder t;
    Bench b;
    VastJournal journal(t.path);
    VastClient client(b.vast, b.clock, journal);
    int noted = 0;
    b.vast.before = [&](std::string const& method, std::string const& body) {
        if (method != "PUT") return;
        std::vector<VastEntry> e;
        VastJournal other(t.path); // what another process would read at this moment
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
    VastLeftovers const l = later.FindLeftovers(b.cancel);
    CHECK(!l.error && l.running.size() == 1 && l.possible.empty() && l.elsewhere.empty() && l.running[0].Label() == s.rental->Label());
    CHECK(later.Start(b.start, b.cancel).error.kind == Kind::OpenRental && b.vast.Count("PUT") == 1);
    CHECK(later.Destroy(l.running[0], 60000).outcome == Outcome::Destroyed && b.vast.Ours() == 0 && b.vast.foreignDeletes == 0);
    std::vector<VastEntry> e;
    CHECK(again.Entries(e) && e.empty());
    for (auto const& f : fs::directory_iterator(t.path)) CHECK(f.path().filename() == "install-id");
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
    CHECK(s.error.kind == Kind::Taken && s.error.text == "gone" && !s.rental && c.vast.Count("PUT") == 3 && c.journal.entries.empty());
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
        VastReply Call(char const* method, std::string const& path, std::string const& body, std::atomic<bool> const& c) override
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
        VastReply Call(char const* method, std::string const& path, std::string const& body, std::atomic<bool> const& c) override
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

TEST(vast_ssh_addresses_are_checked)
{
    struct Odd : FakeVast
    {
        using FakeVast::FakeVast;
        std::string from, to;
        VastReply Call(char const* method, std::string const& path, std::string const& body, std::atomic<bool> const& c) override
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
        CHECK(!s.error && !s.ssh.empty() && (s.ssh[0].port == 40022) == c.direct);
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
        VastReply Call(char const*, std::string const&, std::string const&, std::atomic<bool> const&) override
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

// Everything goes wrong at random, over and over. Whatever happens, no second machine is rented, no foreign one is
// destroyed, no ignored one is rented, and every machine of ours is destroyed or named in the journal.
TEST(vast_random_faults)
{
    std::mt19937 random(20261224);
    auto const chance = [&](int percent) { return static_cast<int>(random() % 100) < percent; };
    int started = 0, open = 0, left = 0, bad = 0;
    for (int round = 0; round < 4000; ++round)
    {
        Bench b;
        FakeVast& v = b.vast;
        int const rate = std::vector<int>{0, 5, 20, 50, 80}[random() % 5];
        v.showDelay = chance(30) ? static_cast<int64_t>(random() % 50000) : 0;
        v.runDelay = chance(10) ? 3600000 : static_cast<int64_t>(random() % 90000);
        v.goneDelay = chance(30) ? static_cast<int64_t>(random() % 60000) : 0;
        v.fault = [&](auto const&, auto const&) { return chance(rate) ? static_cast<Fault>(1 + random() % 8) : Fault::None; };
        v.rented = [&](Machine& m) {
            if (chance(5)) m.price = 0.4;
            if (chance(5)) m.machine = 4242;
            if (chance(3)) m.labelNull = true;
            if (chance(5)) m.status = "exited";
        };
        for (auto& a : v.asks) a.second.taken = chance(30);
        b.start.limits.ignoredByHand = {100 + random() % 6};
        VastOffer dear = b.start.candidates[0];
        dear.id = 50;
        dear.machine = 150;
        dear.perHour = 0.3;
        v.asks[50] = {150, 0.3};
        b.start.candidates.insert(b.start.candidates.begin() + static_cast<int>(random() % 6), dear);
        if (chance(40))
        {
            v.cancel = &b.cancel;
            v.cancelAt = static_cast<int>(random() % 40);
        }

        VastStarted s = b.Go();
        bool ok = b.Accounted();
        if (!s.error)
        {
            ++started;
            ok = ok && s.rental && v.Ours() == 1 && v.machines[s.rental->Id()].price <= 0.201 && v.machines[s.rental->Id()].machine == s.offer.machine;
        }
        else if (!s.rental) ok = ok && v.Ours() == 0; // "nothing runs" must be true
        b.cancel = false;
        v.cancel = nullptr;
        if (s.rental)
        {
            VastDestroyed const d = b.client.Destroy(*s.rental, static_cast<int64_t>(random() % 600000));
            if (d.outcome == Outcome::Destroyed) ok = ok && v.Ours() == 0;
            else ++open;
            ok = ok && b.Accounted();
        }
        // The next start of the application, on a better day.
        VastLeftovers l = b.client.FindLeftovers(b.cancel);
        ok = ok && b.Accounted();
        if (!l.error && l.running.empty() && l.possible.empty()) ok = ok && v.Ours() == 0;
        v.fault = nullptr;
        b.clock.ms += 120000;
        l = b.client.FindLeftovers(b.cancel);
        for (VastRental const& r : l.running) ok = b.client.Destroy(r, 600000).outcome == Outcome::Destroyed && ok;
        // Those without a label: only one whose ID is not known, or on another machine than was rented, may stay.
        for (VastRental const& r : l.possible)
            if (r.Id() != 0) b.client.Destroy(r, 600000);
        left += v.Ours();
        for (auto const& [id, m] : v.machines)
            ok = ok && (id == kForeignId || (m.labelNull && b.journal.entries.count(m.label) && (b.journal.entries[m.label].id == 0 || m.machine == 4242)));
        ok = ok && b.Accounted() && v.second == 0 && v.maxOurs <= 1 && v.foreignDeletes == 0;
        for (int64_t m : v.rentedMachines) ok = ok && m != 150 && static_cast<uint64_t>(m) != b.start.limits.ignoredByHand[0];
        if (!ok && ++bad <= 5) std::printf("  round %d, fault rate %d %%\n", round, rate);
    }
    std::printf("  %d started, %d not confirmed at first, %d without a label left to the journal\n", started, open, left);
    CHECK(bad == 0 && started > 500 && open > 100);
}
