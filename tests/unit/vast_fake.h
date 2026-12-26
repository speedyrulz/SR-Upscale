// A made-up vast.ai in memory, for the tests of its client (test_cpu_vast.cpp) and of a whole run (test_cpu_remoterun.cpp).
// No connection is made. It is for one thread at a time.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../../src/app/Vast.h"
#include "../../src/engine/json.h"

namespace vast_fake
{
    using namespace srup_app;
    using State = VastReply::State;

    // Four offers of a real search on 2026-12-24, without the fields the client does not read.
    inline char const kSample[] = R"({"offers": [
{"id": 66976191, "machine_id": 135918, "verification": "verified", "rentable": true, "rented": false, "is_bid": false, "num_gpus": 1, "gpu_arch": "nvidia", "cpu_arch": "amd64", "compute_cap": 860, "cuda_max_good": 13.5, "gpu_ram": 12288, "reliability": 0.9989425, "direct_port_count": 49, "disk_space": 35.05, "dph_total": 0.05888888888888889, "duration": 546283.0604379177, "hosting_type": 0, "dlperf": 11.041070844, "inet_down": 717.8, "inet_up": 419.1, "inet_down_cost": 0.00390625, "inet_up_cost": 0.00390625, "gpu_name": "RTX 3060", "geolocation": "South Korea, KR"},
{"id": 66107317, "machine_id": 38778, "verification": "verified", "rentable": true, "rented": false, "is_bid": false, "num_gpus": 1, "gpu_arch": "nvidia", "cpu_arch": "amd64", "compute_cap": 890, "cuda_max_good": 12.8, "gpu_ram": 16380, "reliability": 0.996766, "direct_port_count": 24, "disk_space": 344.8100851815243, "dph_total": 0.10055555555555556, "duration": 8319087.060437918, "hosting_type": 0, "dlperf": 22.535070844, "inet_down": 127.9, "inet_up": 97.0, "inet_down_cost": 0.0026041666666666665, "inet_up_cost": 0.00390625, "gpu_name": "RTX 4060 Ti", "geolocation": "China, CN"},
{"id": 65328677, "machine_id": 160764, "verification": "verified", "rentable": true, "rented": false, "is_bid": false, "num_gpus": 1, "gpu_arch": "nvidia", "cpu_arch": "amd64", "compute_cap": 1200, "cuda_max_good": 13.2, "gpu_ram": 16311, "reliability": 0.9881509, "direct_port_count": 198, "disk_space": 1330.0, "dph_total": 0.10166666666666667, "duration": 3269140.0604379177, "hosting_type": 0, "dlperf": 38.334070844, "inet_down": 334.5, "inet_up": 148.3, "inet_down_cost": 0.0026041666666666665, "inet_up_cost": 0.00390625, "gpu_name": "RTX 5060 Ti", "geolocation": "Hungary, HU"},
{"id": 60862970, "machine_id": 146157, "verification": "verified", "rentable": true, "rented": false, "is_bid": false, "num_gpus": 1, "gpu_arch": "nvidia", "cpu_arch": "amd64", "compute_cap": 1200, "cuda_max_good": 13.4, "gpu_ram": 12227, "reliability": 0.9988158, "direct_port_count": 49, "disk_space": 170.0, "dph_total": 0.12833333333333335, "duration": 32062727.060437918, "hosting_type": 0, "dlperf": 49.917070844, "inet_down": 521.8, "inet_up": 246.9, "inet_down_cost": 0.00390625, "inet_up_cost": 0.00390625, "gpu_name": "RTX 5070", "geolocation": "South Korea, KR"}
], "truncated": false})";

    inline std::string const kImage = "ghcr.io/speedyrulz/srup-worker@sha256:" + std::string(64, 'a');
    inline char const kSshKey[] = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA test\n";
    inline char const kForeign[] = "rulz-trainer-x";
    inline int64_t const kForeignId = 500;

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
        explicit MemoryJournal(std::map<std::string, VastEntry>& stored) : VastJournal({}), entries(stored) { m_install = "0123456789abcdef"; }
        VastError Open() override { return {}; }
        bool Entries(std::vector<VastEntry>& out) override
        {
            out.clear();
            for (auto const& [label, e] : entries) out.push_back(e);
            return true;
        }
        bool Save(VastEntry const& e) override
        {
            if (full || e.unreadable) return false;
            entries[e.label] = e;
            return true;
        }
        bool Close(std::string const& label) override
        {
            entries.erase(label);
            return true;
        }
        std::map<std::string, VastEntry>& entries; // outlives this object, as the disk does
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
        bool letGo = false; // DELETE was accepted before it showed up: the client may forget it
    };

    inline std::string Str(std::string const& s) { return "\"" + s + "\""; }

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
        bool lateRefused = false; // DELETE does not know a machine that does not show yet
        bool lateIgnored = false; // or says yes, and it shows up all the same
        std::function<Fault(std::string const& method, std::string const& path)> fault;
        std::function<void(Machine&)> rented; // changes a machine just rented
        std::function<void(std::string const& method, std::string const& body)> before;
        std::function<void(std::string const& method)> after; // once the server has acted
        std::atomic<bool>* cancel = nullptr;
        int cancelAt = -1; // the call during which the user cancels

        struct Sent
        {
            std::string method, path, body;
        };
        std::vector<Sent> calls;
        int foreignDeletes = 0, second = 0, maxOurs = 0;
        std::vector<int64_t> rentedMachines;
        std::string mark; // of the key; empty as in all that was written before there was one
        std::string KeyMark() const override { return mark; }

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
                if (ask == asks.end() || ask->second.taken)
                    return Answer(404, R"({"success":false,"error":"invalid_args","msg":"error 404/3603: no_such_ask Instance type by id 10 is not available."})");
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
                int64_t const from = at == std::string::npos ? 0 : std::stoll(path.substr(at + 12));
                std::string list, next = "null";
                int n = 0;
                for (auto const& [id, m] : machines)
                {
                    if (id <= from || clock.ms < m.shownAt) continue;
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
                if (m == machines.end() || (!there && lateRefused)) return Answer(404, R"({"success":false,"error":"no_such_instance"})");
                if (!there) m->second.letGo = true;
                if (there || !lateIgnored) m->second.goneAt = std::min(m->second.goneAt, clock.ms + goneDelay);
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

        VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& stop) override
        {
            if (before) before(method, body);
            calls.push_back({method, path, body});
            clock.ms += 100;
            Fault f = fault ? fault(method, path) : Fault::None;
            bool const cancelled = cancel && static_cast<int>(calls.size()) - 1 == cancelAt;
            if (cancelled) *cancel = true;
            // A cancel cuts the call short, if it listens, and the server may have acted.
            if (cancelled && stop) f = calls.size() % 2 ? Fault::LostAfter : Fault::LostBefore;
            if (f == Fault::NotSent) return {State::NotSent, 0, {}, "no route"};
            if (f == Fault::LostBefore) return {State::Unknown, 0, {}, "timeout"};
            if (f == Fault::TooMany) return Answer(429, R"({"detail":"API requests too frequent endpoint threshold=4.5"})");
            if (f == Fault::ErrorBefore) return Answer(503, "<html>busy</html>");
            VastReply r = Act(method, path, body);
            if (after) after(method);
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
}
