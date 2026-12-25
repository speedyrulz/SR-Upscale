// The run controller (src/app/RemoteRun.h) with the real vast.ai client and the real session, against a made-up vast.ai
// (vast_fake.h) whose machines have a made-up worker in memory. Time passes some hundred times faster.
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>

#include "../../src/app/RemoteRun.h"
#include "../../src/worker/tests/remote_common.h"
#include "../../src/worker/wire_frame.h"
#include "vast_fake.h"

using namespace srup_app;
using remote_test::FastClock;
using remote_test::Sample;
using vast_fake::Fault;
namespace wire = srup::wire;
using wire::Json;
using Kind = RunEvent::Kind;
using Failure = RemoteLink::Failure;

namespace
{
    constexpr double kModelBytes = 4e9;
    constexpr double kImage = 0.22e9;

    void RealSleep(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

    // ---- the machine's worker

    struct Wire // one connection
    {
        std::mutex m;
        std::condition_variable cv;
        std::string up, down;
        bool closed = false;

        void Close()
        {
            std::lock_guard lock(m);
            closed = true;
            cv.notify_all();
        }
        bool Put(std::string& to, char const* data, size_t n)
        {
            std::lock_guard lock(m);
            if (closed) return false;
            to.append(data, n);
            cv.notify_all();
            return true;
        }
        size_t Take(std::string& from, uint8_t* into, size_t most)
        {
            std::unique_lock lock(m);
            cv.wait(lock, [&] { return closed || !from.empty(); });
            if (closed) return 0;
            size_t const n = std::min(most, from.size());
            std::copy_n(from.begin(), n, into);
            from.erase(0, n);
            return n;
        }
    };

    class WirePipe : public RemotePipe
    {
    public:
        explicit WirePipe(std::shared_ptr<Wire> w) : m_wire(std::move(w)) {}
        ~WirePipe() override { m_wire->Close(); }
        size_t Read(std::span<uint8_t> into) override { return m_wire->Take(m_wire->down, into.data(), into.size()); }
        bool Write(std::span<uint8_t const> b) override { return m_wire->Put(m_wire->up, reinterpret_cast<char const*>(b.data()), b.size()); }
        void Close() override { m_wire->Close(); }
        std::string Problem() override { return "the line ended"; }

    private:
        std::shared_ptr<Wire> m_wire;
    };

    Json Object(std::initializer_list<std::pair<char const*, Json>> fields)
    {
        Json j = Json::object();
        for (auto const& [k, v] : fields) j.set(k, v);
        return j;
    }
    std::string Text(Json const& j, char const* key)
    {
        Json const* v = j.find(key);
        return v && v->as_string() ? *v->as_string() : std::string();
    }
    int Number(Json const& j, char const* key)
    {
        Json const* v = j.find(key);
        return v ? static_cast<int>(v->as_int().value_or(-1)) : -1;
    }

    class Worker
    {
    public:
        // What the tests change, before the machine is reached or with `m` held.
        Failure failure = Failure::None; // instead of a connection
        std::string loadError, watchdog = "ok";
        int protocol = 1;
        bool holdLoad = false, holdWork = false, holdParts = false;
        int64_t tileMs = 2000;
        int tiles = 2;
        std::function<std::string(int nth)> error; // of the nth picture computed

        std::mutex m;
        std::condition_variable cv;
        std::map<std::string, int> computed; // by the pixels' hash
        int begun = 0;
        double bytesIn = 0, bytesOut = 0; // what vast.ai would count
        bool dead = false;

        explicit Worker(FastClock& clock) : m_clock(clock), m_computer([this] { Compute(); }) {}
        ~Worker()
        {
            Die();
            m_computer.join();
            for (std::thread& t : m_threads) t.join();
        }
        void Die()
        {
            std::lock_guard lock(m);
            dead = true;
            Drop();
            cv.notify_all();
        }
        void Drop() // m held
        {
            if (m_now) m_now->Close();
        }
        void Restart() // m held
        {
            m_boot += "x";
            m_pictures.clear(), m_queue.clear();
            m_loaded = false;
            Drop();
            cv.notify_all();
        }
        std::unique_ptr<RemotePipe> Connect()
        {
            std::lock_guard lock(m);
            if (dead || failure != Failure::None) return nullptr;
            Drop();
            auto w = m_now = std::make_shared<Wire>();
            m_threads.emplace_back([this, w] { Serve(w); });
            return std::make_unique<WirePipe>(w);
        }

    private:
        struct Picture
        {
            Json header;
            int w = 0, h = 0, scale = 0, low = 0, tiles = 0;
            std::vector<uint8_t> rgb;
            std::string state = "receiving", code;
            std::vector<uint8_t> result;
            int64_t hiBytes = 0;
            double seconds = 0;
        };

        static Json Binding()
        {
            std::string const print = "sha256:" + std::string(64, 'a');
            return Object({{"engine", "1.2.3"},
                           {"transformer", Object({{"name", "t"}, {"fingerprint", print}, {"bytes", 5}, {"generation", "B"}, {"variant", "4B"}, {"precision", "int8-convrot"}})},
                           {"vae", Object({{"name", "v"}, {"fingerprint", print}, {"bytes", 6}, {"layout", "bfl"}, {"precision", "fp16"}})},
                           {"int8_path", "fused"}, {"timestep", 0.25}, {"attention", "flash2"}});
        }
        void Say(Json const& header, std::vector<uint8_t> const& data = {})
        {
            std::string bytes = wire::frame_head(header, data.size());
            bytes.append(data.begin(), data.end());
            if (m_now && m_now->Put(m_now->down, bytes.data(), bytes.size())) bytesOut += static_cast<double>(bytes.size());
        }
        Json State(std::string const& id, Picture const& p, char const* type = "state")
        {
            Json j = Object({{"type", type}, {"id", id}, {"state", p.state}, {"tiles", tiles}, {"tiles_done", p.tiles}});
            if (p.state == "receiving")
            {
                Json missing = Json::array();
                missing.add(0);
                j.set("missing", missing);
            }
            if (p.state == "failed") j.set("code", p.code), j.set("message", "because");
            if (p.state == "done")
            {
                j.set("width", p.w * p.scale), j.set("height", p.h * p.scale), j.set("parts", 1), j.set("low_bits", p.low);
                j.set("seconds", p.seconds), j.set("binding", Binding());
            }
            return j;
        }
        void SayPart(std::string const& id, Picture const& p)
        {
            if (holdParts) return;
            Say(Object({{"type", "result_part"}, {"id", id}, {"index", 0}, {"codec", "raw"}, {"hi_bytes", p.hiBytes},
                        {"sha256", wire::sha256_hex(p.result.data(), p.result.size())}}), p.result);
        }
        void Compute()
        {
            std::unique_lock lock(m);
            for (;;)
            {
                cv.wait(lock, [&] { return dead || (!m_queue.empty() && m_loaded && !holdWork); });
                if (dead) return;
                std::string const id = m_queue.front();
                m_queue.pop_front();
                if (!m_pictures.count(id)) continue;
                int const nth = ++begun;
                std::string const boot = m_boot;
                bool there = true;
                int64_t const begin = m_clock.NowMs();
                for (int tile = 0; there && tile <= tiles; ++tile)
                {
                    Picture& p = m_pictures[id];
                    p.state = "running", p.tiles = tile;
                    Say(State(id, p));
                    if (tile == tiles) break;
                    // In steps, so that a slow test ends soon.
                    for (int64_t const end = m_clock.NowMs() + tileMs; there && m_clock.NowMs() < end;)
                    {
                        lock.unlock();
                        m_clock.Sleep(std::min<int64_t>(end - m_clock.NowMs(), 2000));
                        lock.lock();
                        there = !dead && m_boot == boot && m_pictures.count(id);
                    }
                }
                if (!there) continue;
                Picture& p = m_pictures[id];
                if (std::string const code = error ? error(nth) : std::string(); !code.empty())
                {
                    p.state = "failed", p.code = code;
                    Say(State(id, p));
                    continue;
                }
                ++computed[Text(p.header, "sha256")];
                std::vector<float> v;
                for (int y = 0; y < p.h * p.scale; ++y)
                    for (int x = 0; x < p.w * p.scale; ++x)
                        for (int c = 0; c < 3; ++c)
                            v.push_back((static_cast<float>(p.rgb[static_cast<size_t>(3 * (y / p.scale * p.w + x / p.scale) + c)]) + 0.25f) / 255.0f);
                std::vector<uint8_t> low(wire::low_bytes(v.size(), p.low));
                p.result.resize(v.size());
                wire::to_fixed(v.data(), v.size(), p.low, p.result.data(), low.data());
                p.hiBytes = static_cast<int64_t>(p.result.size());
                p.result.insert(p.result.end(), low.begin(), low.end());
                p.state = "done", p.seconds = static_cast<double>(m_clock.NowMs() - begin) / 1000;
                Say(State(id, p));
                Say(State(id, p, "result"));
                SayPart(id, p);
            }
        }
        void Serve(std::shared_ptr<Wire> const& w)
        {
            std::string const greeting(wire::kGreeting);
            w->Put(w->down, greeting.data(), greeting.size());
            wire::FrameReader reader;
            std::vector<uint8_t> buffer(100000);
            while (size_t const n = w->Take(w->up, buffer.data(), buffer.size()))
            {
                {
                    std::lock_guard lock(m);
                    bytesIn += static_cast<double>(n);
                }
                std::span<uint8_t const> in(buffer.data(), n);
                while (reader.feed(in) == wire::FrameReader::Status::Frame)
                {
                    std::unique_lock lock(m);
                    if (m_now != w || dead) return;
                    Take(reader.frame(), lock);
                }
            }
        }
        void Take(wire::Frame& f, std::unique_lock<std::mutex>& lock)
        {
            Json const& h = f.header;
            std::string const id = Text(h, "id");
            if (f.type == "hello")
            {
                Json list = Json::array();
                for (auto const& [name, p] : m_pictures) list.add(State(name, p));
                Say(Object({{"type", "welcome"}, {"protocol", protocol}, {"worker", "0"}, {"api", 8}, {"boot", m_boot}, {"watchdog", watchdog}, {"gpu", Json()},
                            {"limits", Object({{"pictures", 8}, {"pixels_in", 100000000}, {"pixels_out", 400000000}})}, {"loaded", Json()}, {"pictures", list}}));
            }
            else if (f.type == "load")
            {
                auto const settings = [&](Json j) {
                    for (char const* key : {"model", "vae", "vae_precision", "int8_path"}) j.set(key, Text(h, key));
                    return j;
                };
                if (!m_loaded)
                {
                    Say(Object({{"type", "loading"}, {"stage", "download"}, {"file", "t"}, {"done", 0}, {"total", static_cast<int64_t>(kModelBytes)}}));
                    if (!m_downloaded) bytesIn += kModelBytes;
                    m_downloaded = true;
                    if (!loadError.empty()) return Say(Object({{"type", "error"}, {"code", loadError}, {"message", "because"}}));
                    auto const mine = m_now;
                    while (holdLoad && !dead && m_now == mine) cv.wait_for(lock, std::chrono::milliseconds(5));
                    if (dead || m_now != mine) return;
                    m_loaded = true;
                    cv.notify_all();
                }
                Say(settings(Object({{"type", "loaded"}, {"binding", Binding()}})));
            }
            else if (f.type == "picture")
            {
                Picture& p = m_pictures[id];
                if (p.w == 0)
                {
                    p.header = h;
                    p.w = Number(h, "width"), p.h = Number(h, "height"), p.scale = Number(h, "scale"), p.low = Number(h, "low_bits");
                }
                Say(State(id, p));
            }
            else if (f.type == "picture_part")
            {
                auto const it = m_pictures.find(id);
                if (it == m_pictures.end() || it->second.state != "receiving") return;
                it->second.rgb = f.data;
                it->second.state = "queued";
                Say(State(id, it->second));
                m_queue.push_back(id);
                cv.notify_all();
            }
            else if (f.type == "get" && m_pictures.count(id)) SayPart(id, m_pictures[id]);
            else if (f.type == "ack" || (f.type == "cancel" && !id.empty())) m_pictures.erase(id);
            else if (f.type == "cancel") m_pictures.clear();
            else if (f.type == "ping") Say(Object({{"type", "pong"}, {"n", Number(h, "n")}}));
        }

        FastClock& m_clock;
        std::shared_ptr<Wire> m_now;
        std::map<std::string, Picture> m_pictures;
        std::deque<std::string> m_queue;
        std::string m_boot = "b";
        bool m_loaded = false, m_downloaded = false;
        std::vector<std::thread> m_threads;
        std::thread m_computer;
    };

    class WorkerLink : public RemoteLink
    {
    public:
        explicit WorkerLink(std::shared_ptr<Worker> w) : m_worker(std::move(w)) {}
        std::unique_ptr<RemotePipe> Connect(VastStop const&) override { return m_worker->Connect(); }
        Failure LastFailure() override
        {
            std::lock_guard lock(m_worker->m);
            return m_worker->failure == Failure::None ? Failure::NotReady : m_worker->failure;
        }
        std::string LastProblem() override { return "nobody there"; }

    private:
        std::shared_ptr<Worker> m_worker;
    };

    // ---- vast.ai, and all that was rented there

    struct World
    {
        struct Rental
        {
            std::string label;
            int64_t id, machine, from, to = 0; // to: gone
            double price;
            std::shared_ptr<Worker> worker;
        };

        explicit World(int speed = 400) : clock(speed)
        {
            vast.runDelay = 0;
            for (int i = 0; i < 4; ++i)
            {
                VastOffer o;
                o.id = 10 + i, o.machine = 100 + i, o.perHour = 0.10 + 0.01 * i, o.diskGb = 30;
                o.downPerGb = 0.005, o.upPerGb = 0.01;
                o.estimate.cost = 0.05, o.estimate.seconds = 600, o.estimate.tileSeconds = 2;
                vast.asks[o.id] = {o.machine, o.perHour};
                offers.push_back(o);
            }
        }

        FastClock clock;
        std::vector<VastOffer> offers;
        std::mutex m; // of all that follows
        vast_fake::FakeClock fake;
        vast_fake::FakeVast vast{fake};
        std::map<std::string, VastEntry> stored;
        std::vector<Rental> rentals;
        std::function<void(Worker&, int nth)> onRent;
        std::function<void(std::string const& method, std::string const& path)> onCall; // may throw
        double credit = 12.5;
        bool offline = false; // no request leaves
        std::atomic<bool> hang{false}; // every request waits until it is told to stop, or for half a minute
        std::atomic<bool> busy{false};
        std::atomic<int> atOnce{0}, keys{0}, calls{0};

        VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& stop)
        {
            if (busy.exchange(true)) ++atOnce;
            struct Free
            {
                std::atomic<bool>& b;
                ~Free() { b = false; }
            } const free{busy};
            ++calls;
            for (int64_t const end = clock.NowMs() + 30000; hang && !stop && clock.NowMs() < end;) RealSleep(1);
            if (hang) return {VastReply::State::Unknown, 0, {}, "timeout"};
            RealSleep(1);
            std::lock_guard lock(m);
            fake.ms = clock.NowMs();
            if (onCall) onCall(method, path);
            if (offline) return {VastReply::State::NotSent, 0, {}, "no route"};
            if (path.find("/users/") != std::string::npos) return {VastReply::State::Answered, 200, "{\"credit\":" + std::to_string(credit) + "}", {}};
            VastReply r = vast.Call(method, path, body, stop);
            Note();
            return r;
        }
        void Note() // m held
        {
            for (auto const& [id, machine] : vast.machines)
                if (id != vast_fake::kForeignId && std::none_of(rentals.begin(), rentals.end(), [&](Rental const& r) { return r.id == id; }))
                {
                    rentals.push_back({machine.label, id, machine.machine, clock.NowMs(), 0, machine.price, std::make_shared<Worker>(clock)});
                    if (onRent) onRent(*rentals.back().worker, static_cast<int>(rentals.size()));
                }
            for (Rental& r : rentals)
            {
                auto const it = vast.machines.find(r.id);
                if (r.to == 0 && (it == vast.machines.end() || it->second.goneAt <= fake.ms)) r.to = clock.NowMs(), r.worker->Die();
            }
        }
        // The host takes the machine away.
        void TakeAway()
        {
            std::lock_guard lock(m);
            fake.ms = clock.NowMs();
            for (Rental& r : rentals) vast.machines.erase(r.id);
            Note();
        }
        std::shared_ptr<Worker> Last()
        {
            std::lock_guard lock(m);
            return rentals.empty() ? nullptr : rentals.back().worker;
        }
        size_t Rented()
        {
            std::lock_guard lock(m);
            return rentals.size();
        }
        int Running()
        {
            std::lock_guard lock(m);
            fake.ms = clock.NowMs();
            return vast.Ours();
        }
        double RealCost()
        {
            std::lock_guard lock(m);
            double cost = 0;
            for (Rental const& r : rentals)
            {
                std::lock_guard other(r.worker->m);
                cost += static_cast<double>((r.to ? r.to : clock.NowMs()) - r.from) / 3600000 * r.price + 0.005 * (kImage + r.worker->bytesIn) / 1e9 +
                        0.01 * r.worker->bytesOut / 1e9;
            }
            return cost;
        }
        std::map<std::string, VastEntry> Stored()
        {
            std::lock_guard lock(m);
            return stored;
        }
    };

    struct Transport : VastTransport
    {
        explicit Transport(World& w) : world(w) {}
        VastReply Call(char const* method, std::string const& path, std::string const& body, VastStop const& stop) override
        {
            return world.Call(method, path, body, stop);
        }
        World& world;
    };

    struct Journal : vast_fake::MemoryJournal
    {
        explicit Journal(World& w) : MemoryJournal(w.stored), world(w) {}
        bool Entries(std::vector<VastEntry>& out) override
        {
            std::lock_guard lock(world.m);
            return MemoryJournal::Entries(out);
        }
        bool Save(VastEntry const& e) override
        {
            std::lock_guard lock(world.m);
            return MemoryJournal::Save(e);
        }
        bool Close(std::string const& label) override
        {
            std::lock_guard lock(world.m);
            return MemoryJournal::Close(label);
        }
        World& world;
    };

    RunHost Host(World& w)
    {
        RunHost h;
        h.transport = [&w] { return std::make_unique<Transport>(w); };
        h.ssh = [&w](std::string&) {
            ++w.keys;
            return RunSsh{vast_fake::kSshKey, [&w](std::vector<VastSsh> const& to) -> std::unique_ptr<RemoteLink> {
                              if (to.empty()) return nullptr;
                              return std::make_unique<WorkerLink>(w.Last());
                          }};
        };
        h.journal = std::make_shared<Journal>(w);
        h.clock = &w.clock;
        return h;
    }

    // ---- the owner: what the user interface will do

    struct Owner
    {
        World& world;
        RemoteRun run;
        std::map<uint64_t, Sample> samples;
        std::map<uint64_t, std::vector<Kind>> last; // the last events of each picture: there must be one
        std::map<uint64_t, RunProblem> problems;
        std::vector<RunEvent> others, ended;
        int wrong = 0;
        std::set<uint64_t> unanswered;
        std::function<void(uint64_t)> save = [this](uint64_t id) { run.Saved(id); };

        explicit Owner(World& w, RunHost h) : world(w), run(std::move(h)) {}
        explicit Owner(World& w) : Owner(w, Host(w)) {}

        RunPicture Picture(uint64_t id)
        {
            Sample const s{20 + static_cast<int>(id % 7), 15 + static_cast<int>(id % 5), 1 + static_cast<int>(id % 2), 4, static_cast<int>(id), false};
            samples[id] = s;
            RunPicture p;
            p.id = id, p.tiles = 2, p.picture = s.picture();
            return p;
        }
        RunRequest Request(int pictures)
        {
            RunRequest r;
            r.offers = world.offers;
            r.confirmedPerHour = 0.2, r.confirmedTotal = 1;
            r.image = vast_fake::kImage;
            r.modelBytes = kModelBytes;
            for (int i = 1; i <= pictures; ++i) r.pictures.push_back(Picture(static_cast<uint64_t>(i)));
            return r;
        }
        bool Step(int ms = 5)
        {
            RunEvent e;
            if (!run.Next(e, ms)) return false;
            if (e.kind == Kind::Done || e.kind == Kind::Failed || e.kind == Kind::NotDone) last[e.picture].push_back(e.kind), problems[e.picture] = e.problem;
            if (e.kind == Kind::Done)
            {
                if (!samples[e.picture].right(e.result)) ++wrong;
                unanswered.insert(e.picture);
                save(e.picture);
            }
            else if (e.kind == Kind::Ended) ended.push_back(std::move(e));
            else if (e.kind >= Kind::KeyTested && e.kind <= Kind::Destroyed) others.push_back(std::move(e));
            else if (e.kind == Kind::Watchdog) others.push_back(std::move(e));
            return true;
        }
        template <typename F>
        bool Until(F&& enough, int ms = remote_test::kPatienceMs)
        {
            auto const end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
            while (!enough())
            {
                Step();
                if (std::chrono::steady_clock::now() > end) return false;
            }
            return true;
        }
        bool UntilPhase(RunPhase p)
        {
            return Until([&] { return run.State().phase == p || !ended.empty(); }) && ended.empty();
        }
        bool Finish(size_t times = 1)
        {
            bool const good = Until([&] { return ended.size() >= times; });
            while (Step(0)) {}
            return good;
        }
        size_t Count(Kind k) const
        {
            return static_cast<size_t>(std::count_if(last.begin(), last.end(), [&](auto const& l) { return l.second.front() == k; }));
        }
        RunError End() const { return ended.empty() ? RunError::Internal : ended.back().problem.kind; }
        // What must hold after every run, however it went.
        bool Sound(double slackSeconds = 90)
        {
            RunState const s = run.State();
            bool good = wrong == 0 && last.size() == samples.size() && world.atOnce == 0 && ended.size() == 1;
            for (auto const& [id, kinds] : last) good = good && kinds.size() == 1 && samples.count(id);
            bool const some = world.Running() > 0;
            {
                std::lock_guard lock(world.m);
                good = good && world.vast.second == 0 && world.vast.maxOurs <= 1 && world.vast.foreignDeletes == 0;
                for (auto const& [id, machine] : world.vast.machines)
                    if (id != vast_fake::kForeignId) good = good && world.stored.count(machine.label);
            }
            good = good && !(some && s.unsettled.empty() && !ended.empty() && ended[0].confirmed);
            double const real = world.RealCost();
            if (!some) good = good && s.cost >= real - 1e-9 && s.cost <= real + slackSeconds * 0.2 / 3600 * std::max<double>(1, s.machines) + 0.021;
            if (!good)
                std::printf("  unsound: wrong %d, pictures %zu of %zu, at once %d, ended %zu (%d '%s' confirmed %d), running %d, second %d, unsettled %zu, cost %.5f real %.5f\n",
                            wrong, last.size(), samples.size(), world.atOnce.load(), ended.size(), static_cast<int>(End()),
                            ended.empty() ? "" : ended[0].problem.text.c_str(), !ended.empty() && ended[0].confirmed, some, world.vast.second, s.unsettled.size(), s.cost, real);
            return good;
        }
    };
}

TEST(run_everything_goes_well)
{
    World w;
    RunHost h = Host(w);
    std::atomic<int> notified{0};
    h.notify = [&] { ++notified; };
    Owner o(w, h);
    RunRequest r = o.Request(12);
    CHECK(o.run.Start(r) == RunStart::Ok && o.run.Start(r) == RunStart::Busy);
    CHECK(o.run.TestKey() == 0 && o.run.FindLeftovers() == 0 && o.run.Search({}, {}) == 0);
    std::set<RunPhase> phases;
    double before = 0;
    bool rises = true;
    CHECK(o.Until([&] {
        RunState const s = o.run.State();
        phases.insert(s.phase);
        rises = rises && s.cost >= before;
        before = s.cost;
        return !o.ended.empty();
    }));
    RunState const s = o.run.State();
    CHECK(o.Sound() && o.Count(Kind::Done) == 12 && o.End() == RunError::None && o.ended[0].confirmed && w.Running() == 0 && w.Stored().empty());
    CHECK(rises && notified > 0 && phases.count(RunPhase::Working) && phases.count(RunPhase::Destroying));
    CHECK(!s.running && !s.taking && s.phase == RunPhase::Idle && s.finished == 12 && s.waiting + s.working + s.unsaved + s.failed + s.notDone == 0);
    CHECK(s.machines == 1 && s.offer.machine == 100 && s.limit == 1 && s.cost > 0.02 && w.keys == 1);
    bool limits = false;
    for (auto const& c : w.vast.calls) limits = limits || c.body.find("SRUP_MAX_MINUTES=80 ") != std::string::npos;
    CHECK(limits && RunMinutes(600) == 80 && RunMinutes(0) == 60 && RunMinutes(1e9) == 240);
    CHECK(o.run.Add(o.Picture(50)) == RunAdd::NotTaken && !o.run.Cancel(1));

    // Another one with the same controller.
    o.last.clear(), o.samples.clear();
    w.vast.asks[10].taken = false;
    CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish(2) && o.Count(Kind::Done) == 2 && w.Running() == 0);
}

TEST(run_refuses_nonsense)
{
    World w;
    Owner o(w);
    RunRequest r = o.Request(2);
    r.offers.clear();
    CHECK(o.run.Start(r) == RunStart::BadRequest);
    r = o.Request(2);
    r.pictures[1].id = 1;
    CHECK(o.run.Start(r) == RunStart::BadRequest);
    r.pictures.clear();
    CHECK(o.run.Start(r) == RunStart::BadRequest);
    r = o.Request(1);
    r.confirmedTotal = 0;
    CHECK(o.run.Start(r) == RunStart::BadRequest);
    CHECK(w.calls == 0);
    o.samples.clear();
    r = o.Request(1);
    r.image = "x";
    CHECK(o.run.Start(r) == RunStart::Ok && o.Finish() && o.End() == RunError::BadRequest && w.Rented() == 0 && o.Sound());
}

// A picture is taken and gets its last event, or it is not taken and never heard of.
TEST(run_add_at_the_last_moment)
{
    int taken = 0, refused = 0;
    double moment = 100; // microseconds after which about every other one is taken
    for (int round = 0; round < 25; ++round)
    {
        World w(1000);
        Owner o(w);
        RunPicture const more = o.Picture(2);
        std::atomic<bool> go{false};
        std::atomic<int> answer{-1};
        auto const spin = [](unsigned us) {
            for (auto const end = std::chrono::steady_clock::now() + std::chrono::microseconds(us); std::chrono::steady_clock::now() < end;) {}
        };
        unsigned const after = static_cast<unsigned>(moment);
        o.save = [&](uint64_t id) {
            if (id == 1) go = true, spin(100);
            o.run.Saved(id);
        };
        std::thread other([&] {
            while (!go) std::this_thread::yield();
            spin(after);
            answer = static_cast<int>(o.run.Add(more));
        });
        CHECK(o.run.Start(o.Request(1)) == RunStart::Ok);
        bool const ended = o.Finish();
        other.join();
        while (o.Step(0)) {}
        if (static_cast<RunAdd>(answer.load()) == RunAdd::Taken) ++taken, moment = std::min(moment * 1.4 + 1, 100000.0);
        else ++refused, moment /= 1.4, o.samples.erase(2);
        CHECK(ended && o.Sound(500) && o.Count(Kind::Done) == o.samples.size());
    }
    std::printf("  %d taken, %d refused\n", taken, refused);
    CHECK(taken > 2 && refused > 2);
}

TEST(run_add_and_cancel)
{
    World w;
    w.onRent = [](Worker& x, int) { x.holdWork = true; };
    Owner o(w);
    CHECK(o.run.Start(o.Request(8)) == RunStart::Ok);
    CHECK(o.run.Add(o.Picture(9)) == RunAdd::Taken && o.run.Add(o.Picture(9)) == RunAdd::Duplicate && o.run.Add(RunPicture{}) == RunAdd::Duplicate);
    CHECK(o.run.Cancel(9) && !o.run.Cancel(9)); // it waits
    CHECK(o.UntilPhase(RunPhase::Working));
    CHECK(o.Until([&] { return w.Last()->begun == 0 && o.run.State().working == 5; }));
    CHECK(o.run.Add(o.Picture(10)) == RunAdd::Taken);
    CHECK(o.run.Cancel(1)); // the session has it
    std::vector<uint64_t> done;
    o.save = [&](uint64_t id) {
        done.push_back(id);
        CHECK(!o.run.Cancel(id)); // too late: it is here
        o.run.Saved(id);
        o.run.Saved(id);
    };
    {
        auto const worker = w.Last();
        std::lock_guard lock(worker->m);
        worker->holdWork = false;
        worker->cv.notify_all();
    }
    CHECK(o.Finish() && o.Sound() && o.End() == RunError::None);
    CHECK(o.Count(Kind::Done) == 8 && o.Count(Kind::NotDone) == 2 && o.problems[1].kind == RunError::Cancelled);
    CHECK((done == std::vector<uint64_t>{2, 3, 4, 5, 6, 7, 8, 10}));

    // All of them, while the machine starts: nothing is left to do.
    World slow;
    slow.vast.runDelay = 400000;
    Owner p(slow);
    CHECK(p.run.Start(p.Request(2)) == RunStart::Ok && p.UntilPhase(RunPhase::Starting));
    CHECK(p.run.Cancel(1) && p.run.Cancel(2) && p.Finish() && p.Sound() && p.End() == RunError::None && slow.Running() == 0);
}

namespace
{
    // Makes the run stay in a phase. `release` lets go what waits outside vast.ai.
    void HoldIn(World& w, RunHost& h, RunPhase phase, std::shared_ptr<std::atomic<bool>> release)
    {
        if (phase == RunPhase::Preparing)
            h.ssh = [ssh = h.ssh, release](std::string& problem) {
                while (!*release) RealSleep(1);
                return ssh(problem);
            };
        if (phase == RunPhase::Renting) w.vast.fault = [n = 0](std::string const& method, std::string const&) mutable { return method == "PUT" && ++n < 3 ? Fault::TooMany : Fault::None; };
        if (phase == RunPhase::Starting) w.vast.runDelay = 100 * 60000;
        w.onRent = [phase](Worker& x, int) {
            if (phase == RunPhase::Connecting) x.failure = Failure::NotReady;
            x.holdLoad = phase == RunPhase::Loading;
            x.holdWork = phase == RunPhase::Working;
            x.holdParts = phase == RunPhase::Fetching;
        };
    }
    RunPhase const kPhases[] = {RunPhase::Preparing, RunPhase::Renting, RunPhase::Starting, RunPhase::Connecting, RunPhase::Loading, RunPhase::Working, RunPhase::Fetching};
}

TEST(run_stop_in_every_phase)
{
    for (RunPhase const phase : kPhases)
        for (bool const atOnce : {false, true})
        {
            World w;
            RunHost h = Host(w);
            auto release = std::make_shared<std::atomic<bool>>(false);
            HoldIn(w, h, phase, release);
            Owner o(w, h);
            CHECK(o.run.Start(o.Request(3)) == RunStart::Ok);
            bool there = false;
            if (phase == RunPhase::Fetching)
            {
                bool here = false;
                there = o.Until([&] {
                    RunEvent e;
                    while (!here && o.run.Next(e, 5)) here = e.kind == Kind::Downloading;
                    return here;
                });
            }
            else there = o.UntilPhase(phase);
            CHECK(there);
            int64_t const asked = w.clock.NowMs();
            o.run.Stop(atOnce);
            CHECK(o.run.State().phase != RunPhase::Idle);
            *release = true;
            o.run.Stop(false);
            if (phase == RunPhase::Fetching && !atOnce) CHECK(o.UntilPhase(RunPhase::Fetching) && !o.run.State().taking);
            bool const good = o.Finish() && o.Sound() && o.End() == RunError::Stopped && o.ended[0].confirmed && w.Running() == 0 && o.Count(Kind::NotDone) == 3;
            int64_t const took = w.clock.NowMs() - asked;
            if (!good) std::printf("  phase %d, at once %d, end %d\n", static_cast<int>(phase), atOnce, static_cast<int>(o.End()));
            CHECK(good && took < 150000);
            if (phase == RunPhase::Preparing) CHECK(w.Rented() == 0);
        }
}

// What is on its way when the run is stopped still comes.
TEST(run_stop_fetches_what_is_computed)
{
    World w(100);
    w.onRent = [](Worker& x, int) { x.holdParts = true; };
    RunHost h = Host(w);
    h.stopFetchMs = 600000;
    Owner o(w, h);
    CHECK(o.run.Start(o.Request(8)) == RunStart::Ok);
    auto const count = [&] {
        auto const worker = w.Last();
        if (!worker) return size_t{0};
        std::lock_guard lock(worker->m);
        return worker->computed.size();
    };
    CHECK(o.Until([&] { return count() >= 2; }));
    o.Until([] { return false; }, 50); // the controller has heard of them
    o.run.Stop();
    CHECK(o.UntilPhase(RunPhase::Fetching));
    {
        auto const worker = w.Last();
        std::lock_guard lock(worker->m);
        worker->holdParts = false;
        worker->Drop(); // a new connection asks for them
    }
    CHECK(o.Finish() && o.Sound() && o.End() == RunError::Stopped && o.Count(Kind::Done) >= 2 && o.Count(Kind::NotDone) >= 1);
}

TEST(run_stop_at_any_moment)
{
    int done = 0, not_ = 0;
    for (unsigned seed = 0; seed < 20; ++seed)
    {
        std::mt19937 rng(seed);
        World w(500);
        w.vast.runDelay = rng() % 3 ? 0 : 20000;
        Owner o(w);
        CHECK(o.run.Start(o.Request(6)) == RunStart::Ok);
        o.Until([] { return false; }, static_cast<int>(rng() % 90));
        for (unsigned i = 0; i <= rng() % 3; ++i) o.run.Stop(rng() % 2);
        bool const good = o.Finish() && o.Sound(500) && w.Running() == 0 && (o.End() == RunError::Stopped || o.Count(Kind::Done) == 6);
        if (!good) std::printf("  seed %u\n", seed);
        CHECK(good);
        done += static_cast<int>(o.Count(Kind::Done)), not_ += static_cast<int>(o.Count(Kind::NotDone));
    }
    std::printf("  %d done, %d not\n", done, not_);
    CHECK(done > 0 && not_ > 0);
}

namespace
{
    // Pictures of 40 seconds until a limit. How many were begun and not finished: none, but a busy computer may upset the
    // forecast, so the best of three counts.
    int BegunInVain(int pictures, std::function<void(RunRequest&)> const& limit, std::function<void(World&, Owner&)> const& check)
    {
        int vain = 1;
        for (int i = 0; i < 3 && vain != 0; ++i)
        {
            World w(400);
            w.onRent = [](Worker& x, int) { x.tileMs = 20000; };
            Owner o(w);
            RunRequest r = o.Request(pictures);
            limit(r);
            CHECK(o.run.Start(r) == RunStart::Ok && o.Finish() && o.Sound());
            check(w, o);
            vain = w.Last()->begun - static_cast<int>(o.Count(Kind::Done));
        }
        return vain;
    }
}

TEST(run_cost_limit)
{
    // $0.10 an hour; the total is enough for some of them.
    CHECK(BegunInVain(200, [](RunRequest& r) { r.confirmedTotal = 0.055; }, [](World& w, Owner& o) {
        double const real = w.RealCost();
        std::printf("  %zu done for $%.4f\n", o.Count(Kind::Done), real);
        CHECK(o.End() == RunError::CostLimit && o.ended[0].confirmed && real <= 0.055 && real > 0.045);
        CHECK(o.Count(Kind::Done) >= 5 && o.Count(Kind::Done) + o.Count(Kind::NotDone) == 200);
    }) == 0);

    // It never starts: the limit counts there too.
    World slow(300);
    slow.vast.runDelay = 100 * 60000;
    slow.offers[0].estimate.cost = 0.01;
    Owner p(slow);
    RunRequest r = p.Request(1);
    r.confirmedTotal = 0.01;
    CHECK(p.run.Start(r) == RunStart::Ok && p.Finish() && p.Sound(200) && p.End() == RunError::CostLimit && slow.RealCost() <= 0.01 && slow.Running() == 0);
}

TEST(run_time_limit)
{
    CHECK(BegunInVain(100, [](RunRequest& r) { r.maxMinutes = 10; }, [](World& w, Owner& o) {
        CHECK(o.End() == RunError::TimeLimit && o.Count(Kind::Done) >= 4);
        CHECK(w.rentals[0].to - w.rentals[0].from < 10 * 60000);
    }) == 0);

    // Far slower than foreseen: what is begun is not waited for beyond the limit.
    World slow(300);
    slow.onRent = [](Worker& x, int) { x.tileMs = 30 * 60000; };
    Owner p(slow);
    RunRequest r = p.Request(3);
    r.maxMinutes = 10;
    CHECK(p.run.Start(r) == RunStart::Ok && p.Finish() && p.Sound(200) && p.End() == RunError::TimeLimit && p.Count(Kind::NotDone) == 3);
    CHECK(slow.rentals[0].to - slow.rentals[0].from < 10 * 60000);
}

TEST(run_ends_with_the_session)
{
    struct
    {
        char const* name;
        std::function<void(Worker&)> break_;
        RunError end;
        size_t machines;
    } const cases[] = {
        {"host key", [](Worker& x) { x.failure = Failure::HostKey; }, RunError::HostKey, 2},
        {"rejected", [](Worker& x) { x.failure = Failure::Rejected; }, RunError::SshRejected, 2},
        {"no program", [](Worker& x) { x.failure = Failure::NoProgram; }, RunError::NoSshProgram, 1},
        {"no answer", [](Worker& x) { x.failure = Failure::NotReady; }, RunError::NoConnection, 2},
        {"download", [](Worker& x) { x.loadError = "download"; }, RunError::ModelDownload, 2},
        {"load", [](Worker& x) { x.loadError = "engine"; }, RunError::ModelLoad, 2},
        {"version", [](Worker& x) { x.protocol = 2; }, RunError::WorkerVersion, 1},
        {"engine", [](Worker& x) { x.error = [](int) { return "engine"; }; }, RunError::EngineFailing, 1},
        {"memory", [](Worker& x) { x.error = [](int) { return "out_of_memory"; }; }, RunError::MachineOutOfMemory, 1},
        {"lost", [](Worker& x) { x.error = [](int n) { return n == 3 ? "device_lost" : ""; }; }, RunError::DeviceLost, 1},
    };
    for (auto const& c : cases)
    {
        World w(1000);
        w.onRent = [&](Worker& x, int) { c.break_(x); };
        Owner o(w);
        CHECK(o.run.Start(o.Request(6)) == RunStart::Ok);
        bool const good = o.Finish() && o.Sound(400) && o.End() == c.end && w.Rented() == c.machines && w.Running() == 0 && w.keys == static_cast<int>(c.machines);
        if (!good) std::printf("  %s: end %d, %zu machines\n", c.name, static_cast<int>(o.End()), w.Rented());
        CHECK(good);
        if (c.machines == 2) CHECK(w.rentals[0].machine != w.rentals[1].machine);
        if (std::string(c.name) == "lost") CHECK(o.Count(Kind::Done) == 2);
        if (std::string(c.name) == "engine") CHECK(o.Count(Kind::Failed) == 3 && o.problems[1].kind == RunError::PictureEngine);
    }
}

TEST(run_second_machine)
{
    {
        World w;
        w.onRent = [](Worker& x, int n) { x.loadError = n == 1 ? "download" : ""; };
        Owner o(w);
        CHECK(o.run.Start(o.Request(6)) == RunStart::Ok);
        CHECK(o.UntilPhase(RunPhase::Destroying));
        CHECK(o.run.Add(o.Picture(7)) == RunAdd::Taken); // between the machines
        std::vector<uint64_t> done;
        o.save = [&](uint64_t id) { done.push_back(id), o.run.Saved(id); };
        CHECK(o.Finish() && o.Sound() && o.End() == RunError::None && o.Count(Kind::Done) == 7 && w.Rented() == 2 && w.keys == 2);
        CHECK(std::is_sorted(done.begin(), done.end()));
        CHECK(o.run.State().machines == 2 && w.rentals[0].to <= w.rentals[1].from);
    }
    // One that vast.ai says does not run.
    {
        World w;
        w.vast.rented = [n = 0](vast_fake::Machine& m) mutable { if (n++ == 0) m.status = "exited"; };
        Owner o(w);
        CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish() && o.Sound() && o.End() == RunError::None && w.Rented() == 2);
    }
    // Not when that is more than was confirmed, not on the same machine, and not while the first may still be there.
    for (int why = 0; why < 3; ++why)
    {
        World w(1000);
        w.onRent = [](Worker& x, int) { x.loadError = "download"; };
        if (why == 1)
            for (VastOffer& f : w.offers) f.machine = 100;
        if (why == 2) w.vast.fault = [](std::string const& method, std::string const&) { return method == "DELETE" ? Fault::ErrorBefore : Fault::None; };
        Owner o(w);
        RunRequest r = o.Request(2);
        if (why == 0) r.confirmedTotal = 0.06; // the first one took 0.02 of it
        CHECK(o.run.Start(r) == RunStart::Ok && o.Finish() && o.Sound() && o.End() == RunError::ModelDownload && w.Rented() == 1);
        CHECK(o.ended[0].confirmed == (why != 2));
    }
    // Not when vast.ai never showed the first: it may still turn up.
    {
        World w(1000);
        w.vast.rented = [&](vast_fake::Machine& m) { m.shownAt = m.goneAt = 0; }; // a contract without a machine
        Owner o(w);
        CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish() && o.End() == RunError::StartFailed && w.keys == 1 && w.Rented() <= 1);
    }
    // Not when something was computed.
    {
        World w;
        w.onRent = [](Worker& x, int) { x.error = [](int n) { return n == 2 ? "device_lost" : ""; }; };
        Owner o(w);
        CHECK(o.run.Start(o.Request(4)) == RunStart::Ok && o.Finish() && o.Sound() && o.End() == RunError::DeviceLost && w.Rented() == 1 && o.Count(Kind::Done) == 1);
    }
}

TEST(run_machine_goes_away)
{
    for (int why = 0; why < 3; ++why)
    {
        World w(200);
        w.onRent = [](Worker& x, int) { x.error = [&x](int n) { x.holdWork = n == 2; return ""; }; };
        Owner o(w);
        CHECK(o.run.Start(o.Request(6)) == RunStart::Ok && o.Until([&] { return o.Count(Kind::Done) == 2; }));
        int64_t const at = w.clock.NowMs();
        if (why == 0) w.TakeAway();
        else
        {
            std::lock_guard lock(w.m);
            for (auto& [id, m] : w.vast.machines)
                if (id != vast_fake::kForeignId) m.status = "exited", m.message = "stopped";
            if (why == 2) w.credit = -0.01;
            w.rentals[0].worker->Die();
        }
        CHECK(o.Finish() && o.Sound(400) && o.Count(Kind::Done) == 2 && o.Count(Kind::NotDone) == 4 && w.Running() == 0);
        CHECK(o.End() == (why == 0 ? RunError::MachineGone : why == 1 ? RunError::MachineStopped : RunError::NoCredit));
        CHECK(w.clock.NowMs() - at < 200000); // the session alone would wait 5 minutes
    }
}

TEST(run_connection_comes_back)
{
    World w(200);
    Owner o(w);
    CHECK(o.run.Start(o.Request(12)) == RunStart::Ok);
    for (size_t n = 1; n < 10; n += 2)
    {
        CHECK(o.Until([&] { return o.Count(Kind::Done) >= n; }));
        auto const worker = w.Last();
        std::lock_guard lock(worker->m);
        if (n == 5) worker->Restart();
        else worker->Drop();
    }
    CHECK(o.Finish() && o.Sound() && o.End() == RunError::None && o.Count(Kind::Done) == 12 && w.Rented() == 1);
}

TEST(run_not_confirmed_and_tried_again)
{
    for (bool const ask : {false, true})
    {
        World w(1000);
        std::atomic<bool> broken{true};
        w.vast.fault = [&](std::string const& method, std::string const&) { return broken && method == "DELETE" ? Fault::ErrorBefore : Fault::None; };
        Owner o(w);
        CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish());
        CHECK(o.Sound() && o.End() == RunError::None && !o.ended[0].confirmed && w.Running() == 1);
        RunState s = o.run.State();
        CHECK(s.unsettled.size() == 1 && s.unsettled[0].id == w.rentals[0].id && s.unsettled[0].label == w.rentals[0].label && s.unsettled[0].last.kind == RunError::VastServer);
        CHECK(o.run.Start(o.Request(2)) == RunStart::Unsettled);
        CHECK(o.run.State().cost >= s.cost);
        if (ask)
        {
            CHECK(o.run.DestroyAgain() && o.Until([&] { return !o.others.empty(); }));
            CHECK(o.others[0].kind == Kind::Destroyed && o.others[0].problem.kind == RunError::VastServer && o.run.State().unsettled.size() == 1);
            o.others.clear();
        }
        // Other work goes on meanwhile.
        CHECK(o.run.TestKey() != 0 && o.Until([&] { return !o.others.empty(); }) && o.others[0].kind == Kind::KeyTested && !o.others[0].problem);
        o.others.clear();
        broken = false;
        if (ask) CHECK(o.run.DestroyAgain());
        CHECK(o.Until([&] { return !o.others.empty(); }) && o.others[0].kind == Kind::Destroyed && !o.others[0].problem && o.others[0].machine.id == w.rentals[0].id);
        CHECK(o.run.State().unsettled.empty() && w.Running() == 0 && w.Stored().empty() && !o.run.DestroyAgain());
        double const cost = o.run.State().cost;
        RealSleep(20);
        CHECK(o.run.State().cost == cost && cost >= w.RealCost());
        o.last.clear(), o.samples.clear();
        CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish(2) && o.End() == RunError::None);
    }
}

// The rental's answer is lost, and the list cannot be read: nobody knows whether there is a machine.
TEST(run_rental_unclear)
{
    for (bool const rented : {true, false})
    {
        World w(rented ? 1000 : 5000);
        std::atomic<bool> broken{true};
        w.vast.fault = [&](std::string const& method, std::string const& path) {
            if (method == "PUT") return rented ? Fault::LostAfter : Fault::LostBefore;
            return broken && path.starts_with("/api/v1/") ? Fault::ErrorBefore : Fault::None;
        };
        Owner o(w);
        CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish() && o.End() == RunError::RentUnclear && !o.ended[0].confirmed && o.Sound(2000));
        CHECK(o.run.State().unsettled.size() == 1 && !o.run.State().unsettled[0].label.empty() && o.run.State().unsettled[0].id == 0);
        broken = false;
        // With a machine at once, without one after an hour of looking.
        CHECK(o.Until([&] { return o.run.State().unsettled.empty(); }) && w.Running() == 0 && w.Stored().empty());
        CHECK(o.run.State().machines == 1);
    }
}

TEST(run_exit_in_every_phase)
{
    for (RunPhase const phase : kPhases)
        for (bool const online : {true, false})
        {
            if (phase == RunPhase::Fetching) continue;
            World w(online ? 200 : 20); // what is not given up would take 15 seconds
            RunHost h = Host(w);
            auto release = std::make_shared<std::atomic<bool>>(phase != RunPhase::Preparing);
            HoldIn(w, h, phase, release);
            size_t rented = 0;
            {
                Owner o(w, h);
                CHECK(o.run.Start(o.Request(3)) == RunStart::Ok && o.UntilPhase(phase));
                w.hang = !online;
                *release = true;
                auto const begin = std::chrono::steady_clock::now();
                bool const clean = o.run.Shutdown(online ? 20000 : 100);
                CHECK(o.run.Start(o.Request(1)) == RunStart::Closing && o.run.TestKey() == 0);
                if (online) CHECK(clean && w.Running() == 0 && w.Stored().empty());
                CHECK(o.Finish() && o.Sound(400) && o.Count(Kind::NotDone) == 3);
                CHECK(std::chrono::steady_clock::now() - begin < std::chrono::seconds(online ? 20 : 4));
                rented = w.Rented();
            }
            if (online) continue;
            if (rented > 0 && phase != RunPhase::Renting) CHECK(w.Running() == 1 && w.Stored().size() == 1);
            // The next start finds it.
            w.hang = false;
            Owner next(w);
            CHECK(next.run.FindLeftovers() != 0 && next.Until([&] { return !next.others.empty(); }));
            RunEvent const found = std::move(next.others[0]);
            CHECK(found.kind == Kind::Leftovers && !found.problem && found.leftovers.running.size() == static_cast<size_t>(w.Running()));
            if (found.leftovers.running.empty()) continue;
            next.others.clear();
            CHECK(next.run.Destroy(found.leftovers.running) != 0 && next.Until([&] { return !next.others.empty(); }));
            CHECK(next.others[0].kind == Kind::Destroyed && !next.others[0].problem && w.Running() == 0 && w.Stored().empty());
        }
}

TEST(run_owner_is_slow_or_fails)
{
    World w(200);
    Owner o(w);
    std::vector<uint64_t> told;
    o.save = [&](uint64_t id) { told.push_back(id); };
    CHECK(o.run.Start(o.Request(4)) == RunStart::Ok && o.Until([&] { return told.size() == 4; }));
    o.Until([] { return false; }, 300); // a minute
    CHECK(w.Running() == 1 && o.ended.empty() && o.run.State().unsaved == 4 && o.run.State().taking);
    o.run.SaveFailed(told[0]);
    for (size_t i = 1; i < 4; ++i) o.run.Saved(told[i]);
    CHECK(o.Finish() && o.Sound() && o.End() == RunError::None && w.Running() == 0);
    CHECK(o.run.State().failed == 1 && o.run.State().finished == 3 && o.run.State().unsaved == 0);
}

TEST(run_nothing_can_be_saved)
{
    World w;
    Owner o(w);
    o.save = [&](uint64_t id) { o.run.SaveFailed(id); };
    CHECK(o.run.Start(o.Request(12)) == RunStart::Ok && o.Finish() && o.Sound() && o.End() == RunError::None && o.run.State().failed == 12);
}

// A callback that does not return keeps the run from ending, but not the machine from being destroyed.
TEST(run_pixels_that_hang)
{
    World w;
    Owner o(w);
    std::atomic<bool> called{false}, go{false};
    RunRequest r = o.Request(2);
    r.pictures[1].picture.pixels = [&, pixels = r.pictures[1].picture.pixels] {
        called = true;
        while (!go) RealSleep(1);
        return pixels();
    };
    CHECK(o.run.Start(r) == RunStart::Ok && o.Until([&] { return called.load(); }));
    o.run.Stop();
    CHECK(o.Until([&] { return w.Running() == 0; }, 5000) && o.ended.empty());
    go = true;
    CHECK(o.Finish() && o.Sound() && o.End() == RunError::Stopped);
}

TEST(run_owner_never_answers)
{
    World w(1000);
    Owner o(w);
    std::vector<uint64_t> told;
    o.save = [&](uint64_t id) { told.push_back(id); };
    CHECK(o.run.Start(o.Request(9)) == RunStart::Ok && o.Finish() && o.Sound(200) && o.End() == RunError::NotSaved && w.Running() == 0);
    CHECK(told.size() == 5 && o.Count(Kind::Done) == 5 && o.Count(Kind::NotDone) == 4);
    CHECK(w.rentals[0].to - w.rentals[0].from < 14 * 60000 && o.run.State().unsaved == 5);
    o.run.Saved(told[0]); // late is not lost
    CHECK(o.run.State().finished == 1 && o.run.State().unsaved == 4);
}

TEST(run_leftovers_block_a_run)
{
    World w;
    {
        std::lock_guard lock(w.m);
        std::string const label = "srup-0123456789abcdef-0000000000000001";
        w.vast.machines[700] = {label, false, 55, 0.1};
        w.vast.maxOurs = 1;
        w.stored[label] = {label, 5, 55, 0.1, 1800000000, 700, 1800000000, true};
    }
    Owner o(w);
    CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish() && o.End() == RunError::OpenRental && o.Count(Kind::NotDone) == 2 && w.Running() == 1);
    CHECK(o.ended[0].confirmed && o.run.State().cost == 0 && o.run.State().unsettled.empty());
    CHECK(o.run.FindLeftovers() != 0 && o.Until([&] { return !o.others.empty(); }) && o.others[0].leftovers.running.size() == 1);
    std::vector<VastRental> const found = o.others[0].leftovers.running;
    o.others.clear();
    uint64_t const request = o.run.Destroy(found);
    CHECK(request != 0 && o.run.Start(o.Request(2)) == RunStart::Busy);
    CHECK(o.Until([&] { return !o.others.empty(); }) && o.others[0].request == request && o.others[0].machine.id == 700 && !o.others[0].problem);
    CHECK(w.Running() == 0);
    o.last.clear(), o.samples.clear();
    CHECK(o.Until([&] { return o.run.Start(o.Request(2)) == RunStart::Ok; }) && o.Finish(2) && o.End() == RunError::None);
}

TEST(run_looks)
{
    World w;
    RunHost h = Host(w);
    std::atomic<bool> key{true};
    h.transport = [&]() -> std::unique_ptr<VastTransport> { return key ? std::make_unique<Transport>(w) : nullptr; };
    Owner o(w, h);
    VastNeeds needs;
    needs.gpuRamMiB = 12000;
    VastLimits limits;
    limits.ignoredByHand = {38778, 1, 2};
    // The second search takes the place of the first; the others are answered in order.
    w.hang = true;
    uint64_t const a = o.run.TestKey();
    CHECK(o.Until([&] { return w.calls > 0; }));
    uint64_t const b = o.run.Search(needs, limits), c = o.run.FindLeftovers(), d = o.run.Search(needs, limits);
    w.hang = false;
    CHECK(o.Until([&] { return o.others.size() == 4; }));
    CHECK(o.others[0].request == a && o.others[1].request == b && o.others[2].request == c && o.others[3].request == d);
    CHECK(o.others[1].problem.kind == RunError::Cancelled && o.others[1].offers.empty());
    CHECK(!o.others[2].problem && !o.others[3].problem && o.others[3].offers.size() == 3 && o.others[3].ignored == 3);
    o.others.clear();
    CHECK(o.run.TestKey() != 0 && o.Until([&] { return !o.others.empty(); }) && !o.others[0].problem && o.others[0].account.credit == 12.5);
    limits.ignoredFile = "there/is/no/such/file.txt";
    CHECK(o.run.Search(needs, limits) != 0 && o.Until([&] { return o.others.size() == 2; }) && o.others[1].problem.kind == RunError::IgnoredList);
    key = false;
    o.others.clear();
    CHECK(o.run.TestKey() != 0 && o.Until([&] { return !o.others.empty(); }) && o.others[0].problem.kind == RunError::NoKey);
    CHECK(o.run.TestKey(std::make_shared<Transport>(w)) != 0 && o.Until([&] { return o.others.size() == 2; }) && !o.others[1].problem);
    CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish() && o.End() == RunError::NoKey && o.Sound());
}

TEST(run_keys_first)
{
    World w;
    RunHost h = Host(w);
    h.ssh = [](std::string& problem) -> std::optional<RunSsh> {
        problem = "no ssh-keygen";
        return {};
    };
    Owner o(w, h);
    CHECK(o.run.Start(o.Request(2)) == RunStart::Ok && o.Finish() && o.Sound() && o.End() == RunError::SshKeys && o.ended[0].problem.text == "no ssh-keygen");
    CHECK(w.calls == 0 && o.run.State().cost == 0);
}

TEST(run_watchdog_is_told)
{
    for (char const* state : {"no_key", "failing", "ok"})
    {
        World w;
        w.onRent = [&](Worker& x, int) { x.watchdog = state; };
        Owner o(w);
        CHECK(o.run.Start(o.Request(1)) == RunStart::Ok && o.Finish() && o.Sound());
        bool const bad = std::string(state) != "ok";
        CHECK(o.others.size() == (bad ? 1u : 0u));
        if (bad) CHECK(o.others[0].kind == Kind::Watchdog && o.others[0].watchdog == o.run.State().watchdog);
    }
}

// Whatever is thrown, wherever: the machine goes away.
TEST(run_exceptions)
{
    int threw = 0;
    for (int at = 1; at < 14; ++at)
    {
        World w(at == 1 ? 5000 : 1000);
        int n = 0;
        w.onCall = [&](std::string const&, std::string const&) {
            if (++n == at) throw std::runtime_error("thrown by the test");
        };
        Owner o(w);
        CHECK(o.run.Start(o.Request(2)) == RunStart::Ok);
        // With the first call it stays unclear for an hour whether there is a machine.
        bool const good = o.Finish() && o.Sound(400) && o.Until([&] { return o.run.State().unsettled.empty(); }) && w.Running() == 0 && w.Stored().empty();
        if (!good) std::printf("  call %d, end %d\n", at, static_cast<int>(o.End()));
        CHECK(good);
        threw += o.End() == RunError::Internal;
    }
    CHECK(threw >= 3);
    for (int where = 0; where < 3; ++where)
    {
        World w;
        RunHost h = Host(w);
        if (where == 0) h.ssh = [](std::string&) -> std::optional<RunSsh> { throw std::runtime_error("x"); };
        if (where == 1)
            h.ssh = [](std::string&) {
                return RunSsh{vast_fake::kSshKey, [](std::vector<VastSsh> const&) -> std::unique_ptr<RemoteLink> { throw 1; }};
            };
        if (where == 2) h.notify = [] { throw 2; };
        Owner o(w, h);
        RunRequest r = o.Request(2);
        r.pictures[0].picture.pixels = []() -> RemotePixels { throw std::runtime_error("no picture"); };
        CHECK(o.run.Start(r) == RunStart::Ok && o.Finish() && o.Sound() && w.Running() == 0);
        CHECK(o.End() == (where == 2 ? RunError::None : RunError::Internal));
        if (where == 2) CHECK(o.problems[1].kind == RunError::NoPixels && o.Count(Kind::Done) == 1);
    }
}

TEST(run_random_faults)
{
    auto const until = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    int rounds = 0, done = 0, notDone = 0, two = 0, open = 0;
    std::map<RunError, int> ends;
    for (unsigned seed = 1; std::chrono::steady_clock::now() < until; ++seed, ++rounds)
    {
        std::mt19937 rng(seed), net(seed + 1000);
        auto const pick = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); };
        World w(1000);
        w.vast.runDelay = pick(3) * 10000;
        w.vast.showDelay = pick(3) ? 0 : 8000;
        int const badness = pick(4) * 8; // of 100 requests
        std::atomic<bool> quiet{false};
        w.vast.fault = [&](std::string const&, std::string const&) {
            if (quiet || static_cast<int>(net() % 100) >= badness) return Fault::None;
            return static_cast<Fault>(1 + net() % 8);
        };
        int const breaks = pick(6);
        w.onRent = [&](Worker& x, int n) {
            if (breaks == 0 && n == 1) x.loadError = "download";
            if (breaks == 1 && n == 1) x.failure = Failure::HostKey;
            if (breaks == 2) x.error = [](int k) { return k % 3 == 0 ? "engine" : ""; };
            x.tileMs = 1000;
        };
        RunHost h = Host(w);
        Owner o(w, h);
        std::set<uint64_t> unsaved;
        o.save = [&](uint64_t id) { unsaved.insert(id); };
        RunRequest r = o.Request(1 + pick(8));
        if (pick(4) == 0) r.confirmedTotal = 0.05 + 0.01 * pick(4);
        CHECK(o.run.Start(r) == RunStart::Ok);
        uint64_t next = 100;
        bool good = o.Until([&] {
            if (!unsaved.empty() && pick(2) == 0)
            {
                pick(8) ? o.run.Saved(*unsaved.begin()) : o.run.SaveFailed(*unsaved.begin());
                unsaved.erase(unsaved.begin());
            }
            if (pick(12) == 0)
            {
                RunPicture const p = o.Picture(next);
                if (o.run.Add(p) != RunAdd::Taken) o.samples.erase(next);
                ++next;
            }
            if (pick(40) == 0) o.run.Cancel(static_cast<uint64_t>(1 + pick(8)));
            if (pick(600) == 0) o.run.Stop(pick(2) == 0);
            if (auto const worker = pick(15) == 0 ? w.Last() : nullptr)
            {
                std::lock_guard lock(worker->m);
                pick(5) ? worker->Drop() : worker->Restart();
            }
            if (pick(1500) == 0) w.TakeAway();
            return !o.ended.empty() || next > 140;
        });
        good = good && o.Finish() && o.Sound(2000);
        two += w.Rented() > 1;
        ++ends[o.End()];
        done += static_cast<int>(o.Count(Kind::Done)), notDone += static_cast<int>(o.Count(Kind::NotDone));
        // Once vast.ai answers again, nothing stays.
        quiet = true;
        open += !o.run.State().unsettled.empty();
        good = good && o.Until([&] { return o.run.State().unsettled.empty(); }) && w.Running() == 0;
        if (!good) std::printf("  seed %u, end %d, breaks %d, badness %d\n", seed, static_cast<int>(o.End()), breaks, badness);
        CHECK(good);
    }
    std::printf("  %d rounds, %d done, %d not, %d with two machines, %d not confirmed at first, %zu kinds of end\n", rounds, done, notDone, two, open, ends.size());
    CHECK(done > 0 && ends.size() > 1);
}
